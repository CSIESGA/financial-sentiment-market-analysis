"""GPU benchmark, budget-aware full fine-tuning, validation-only selection."""
import time, json, math, gc, platform
import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, DataCollatorWithPadding, get_linear_schedule_with_warmup, set_seed
from huggingface_hub import HfApi
from torch.utils.data import DataLoader
from .config import MODEL, SEED, LABEL_TO_ID
from .dataset import audit, weights, token_lengths, encode, digest
from .model import build, loss_fn, better
from src.evaluation.metrics import evaluate, LABELS

def run(root, output, loss_mode, revision=None):
    if loss_mode not in ("balanced","standard"): raise ValueError("Explicit loss approval required")
    if not torch.cuda.is_available(): raise RuntimeError("GPU required")
    total=time.monotonic()
    summary,frames=audit(root)
    revision=revision or HfApi().model_info(MODEL).sha
    if len(revision)!=40 or any(c not in "0123456789abcdef" for c in revision): raise ValueError("Immutable revision required")
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=revision)
    set_seed(SEED)
    model=build(revision)
    download=time.monotonic()-total
    start=time.monotonic()
    stats=token_lengths(tokenizer,frames["train"])
    max_length=128 if stats["truncated_128"]/len(frames["train"])<=.01 else 256
    batch=16 if torch.cuda.get_device_properties(0).total_memory>=10*1024**3 else 8
    collator=DataCollatorWithPadding(tokenizer,pad_to_multiple_of=8)
    train=DataLoader(encode(tokenizer,frames["train"],max_length),batch_size=batch,shuffle=True,collate_fn=collator,generator=torch.Generator().manual_seed(SEED))
    val=DataLoader(encode(tokenizer,frames["validation"],max_length),batch_size=batch*2,collate_fn=collator)
    data_seconds=time.monotonic()-start
    gpu=torch.cuda.get_device_properties(0)
    fp16=gpu.major>=7
    w=torch.tensor(weights(frames["train"]),device="cuda") if loss_mode=="balanced" else None
    def make_optimizer(m):
        groups=[{"params":[p for n,p in m.named_parameters() if not n.endswith("bias") and "LayerNorm.weight" not in n],"weight_decay":.01},
                {"params":[p for n,p in m.named_parameters() if n.endswith("bias") or "LayerNorm.weight" in n],"weight_decay":0.}]
        return torch.optim.AdamW(groups,lr=2e-5)
    def step(m,b,opt,scaler,scheduler=None):
        opt.zero_grad(set_to_none=True)
        b={k:v.cuda() for k,v in b.items()}; y=b.pop("labels")
        with torch.autocast("cuda",enabled=fp16,dtype=torch.float16):
            logits=m(**b).logits
            loss=loss_fn(logits,y,w)
        if not torch.isfinite(loss): raise ValueError("Nonfinite loss")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        scale=scaler.get_scale()
        scaler.step(opt); scaler.update()
        if scheduler and scaler.get_scale()>=scale: scheduler.step()
        return float(loss.detach()),len(y)
    def evaluate_val(m):
        m.eval(); ys=[]; ps=[]; numerator=0.; denominator=0.
        with torch.no_grad():
            for b in val:
                b={k:v.cuda() for k,v in b.items()}; y=b.pop("labels")
                with torch.autocast("cuda",enabled=fp16,dtype=torch.float16): logits=m(**b).logits
                loss=loss_fn(logits,y,w)
                d=float(w[y].sum()) if w is not None else len(y)
                numerator+=float(loss)*d;denominator+=d
                ys.extend(y.tolist());ps.extend(logits.argmax(-1).tolist())
        return dict(loss=numerator/denominator,**evaluate([LABELS[i] for i in ys],[LABELS[i] for i in ps]))
    clock=time.monotonic()
    deadline=clock+29*60
    model=model.cuda().train()
    opt=make_optimizer(model); scaler=torch.amp.GradScaler("cuda",enabled=fp16)
    torch.cuda.reset_peak_memory_stats()
    durations=[]
    for i,b in enumerate(train):
        s=time.monotonic(); step(model,b,opt,scaler); torch.cuda.synchronize()
        if i>=3: durations.append(time.monotonic()-s)
        if i==12: break
    s=time.monotonic(); evaluate_val(model); torch.cuda.synchronize(); val_est=time.monotonic()-s
    peak=torch.cuda.max_memory_allocated()
    del model,opt,scaler; gc.collect(); torch.cuda.empty_cache()
    estimate=float(np.mean(durations))*len(train)*1.25+val_est*1.25+45
    epochs=min(3,int((min(deadline,clock+25*60)-time.monotonic()-60)//estimate))
    print(dict(gpu=gpu.name,vram=gpu.total_memory,fp16=fp16,token_lengths=stats,max_length=max_length,estimated_epoch_seconds=estimate,epochs=epochs),flush=True)
    if epochs<1: raise RuntimeError("Full fine-tuning cannot fit budget; consult user")
    benchmark_seconds=time.monotonic()-clock
    set_seed(SEED); train.generator.manual_seed(SEED)
    model=build(revision).cuda(); opt=make_optimizer(model)
    if not all(p.requires_grad for p in model.bert.parameters()): raise RuntimeError("Encoder is frozen")
    scaler=torch.amp.GradScaler("cuda",enabled=fp16)
    scheduler=get_linear_schedule_with_warmup(opt,math.ceil(.1*epochs*len(train)),epochs*len(train))
    history=[]; steps=[]; best=None; global_step=0
    output.mkdir(parents=True,exist_ok=True)
    training_seconds=validation_seconds=saving_seconds=0.
    reserve=max(60,val_est*1.5+45)
    for epoch in range(1,epochs+1):
        if time.monotonic()+reserve>=deadline: break
        model.train(); losses=[]; samples=0; s=time.monotonic(); torch.cuda.reset_peak_memory_stats()
        for b in train:
            if time.monotonic()+reserve>=deadline: break
            lr=opt.param_groups[0]["lr"]
            value,n=step(model,b,opt,scaler,scheduler); samples+=n; losses.append(value); global_step+=1
            steps.append(dict(step=global_step,epoch=epoch,loss=value,lr=lr))
        torch.cuda.synchronize(); elapsed=time.monotonic()-s; training_seconds+=elapsed
        if not losses: break
        s=time.monotonic(); metrics=evaluate_val(model); validation_seconds+=time.monotonic()-s
        record=dict(epoch=epoch,global_step=global_step,complete=len(losses)==len(train),training_loss=float(np.mean(losses)),training_seconds=elapsed,throughput=samples/elapsed,peak_memory=torch.cuda.max_memory_allocated(),validation=metrics)
        history.append(record); print(record,flush=True)
        if better(metrics["macro_f1"],best):
            best=metrics["macro_f1"]; best_epoch=epoch
            s=time.monotonic()
            model.save_pretrained(output); tokenizer.save_pretrained(output)
            saving_seconds+=time.monotonic()-s
            (output/"checkpoint_progress.json").write_text(json.dumps(dict(revision=revision,loss_mode=loss_mode,best_epoch=best_epoch,history=history,steps=steps),indent=2),encoding="utf-8")
        else: break
        if not record["complete"]: break
    if best is None: raise RuntimeError("No validated checkpoint")
    meta=dict(model=MODEL,revision=revision,labels=LABEL_TO_ID,seed=SEED,split_hashes=summary["output_sha256"],raw_sha256=summary["raw_sha256"],loss_mode=loss_mode,class_weights=weights(frames["train"]) if w is not None else None,
        max_length=max_length,batch_size=batch,eval_batch_size=batch*2,epochs=epochs,learning_rate=2e-5,weight_decay=.01,warmup_ratio=.1,gradient_clipping=1.,fp16=fp16,best_epoch=best_epoch,history=history,steps=steps,token_lengths=stats,gpu=gpu.name,vram=gpu.total_memory,benchmark_peak_memory=peak,estimated_epoch_seconds=estimate,
        python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,download_seconds=download,data_seconds=data_seconds,benchmark_seconds=benchmark_seconds,training_seconds=training_seconds,validation_seconds=validation_seconds,saving_seconds=saving_seconds,gpu_wall_seconds=time.monotonic()-clock,total_seconds=time.monotonic()-total)
    meta["files"]={f.name:digest(f) for f in output.iterdir() if f.is_file() and f.name!="metadata.json"}
    (output/"metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    return meta
