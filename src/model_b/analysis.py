"""Exploratory train-fitted PCA and semantic probes; never used in selection."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

PROBES=[
 ("synonyms","Operating profit increased.","Operating earnings rose."),
 ("negation","Operating profit increased.","Operating profit did not increase."),
 ("numbers","Revenue rose by 2%.","Revenue rose by 200%."),
 ("comparison","Profit increased from 5 to 10 million euros.","Profit decreased from 10 to 5 million euros."),
 ("mixed","Revenue rose but profit fell.","Revenue and profit rose.")
]

def analyze(encoder,x,y,v,yv,tn,vn,sn,private,output,train=None):
    pca=PCA(n_components=2,random_state=42).fit(x)
    projection=pca.transform(x)
    fig,ax=plt.subplots()
    for label in ("negative","neutral","positive"):
        mask=np.asarray(y)==label
        ax.scatter(*projection[mask].T,s=5,alpha=.35,label=label)
    ax.legend(); ax.set(title="Train PCA (exploratory)",xlabel="PC1",ylabel="PC2")
    fig.savefig(output/"pca.png",dpi=140); plt.close(fig)
    fig,ax=plt.subplots()
    for name,norms in [("train",tn),("validation",vn),("test",sn)]:
        ax.hist(np.asarray(norms,dtype=np.float64),bins=35,alpha=.45,label=name)
    ax.legend(); ax.set(title="Encoder output norms (before explicit L2)",xlabel="L2 norm")
    fig.savefig(output/"norms.png",dpi=140); plt.close(fig)
    labels=("negative","neutral","positive")
    centroids={k:x[np.asarray(y)==k].mean(axis=0) for k in labels}
    similarity={a:{b:float(centroids[a]@centroids[b]/(np.linalg.norm(centroids[a])*np.linalg.norm(centroids[b]))) for b in labels} for a in labels}
    vectors=encoder.encode([s for _,a,b in PROBES for s in (a,b)])
    probes=[dict(kind=kind,a=a,b=b,cosine=float(vectors[2*i]@vectors[2*i+1])) for i,(kind,a,b) in enumerate(PROBES)]
    if train is not None:
        import pandas as pd
        sim=x@x.T
        np.fill_diagonal(sim,-np.inf)
        neighbors=sim.argmax(axis=1)
        ranked=np.argsort(sim.max(axis=1))[::-1][:30]
        pd.DataFrame([dict(row_id=int(train.iloc[i].row_id),neighbor_id=int(train.iloc[neighbors[i]].row_id),
            text=train.iloc[i].text,neighbor_text=train.iloc[neighbors[i]].text,
            sentiment=train.iloc[i].sentiment,neighbor_sentiment=train.iloc[neighbors[i]].sentiment,
            cosine=float(sim[i,neighbors[i]])) for i in ranked]).to_csv(private/"semantic_neighbors.csv",index=False)
    return dict(pca_explained_variance=pca.explained_variance_ratio_.tolist(),centroid_cosine=similarity,synthetic_probes=probes)
