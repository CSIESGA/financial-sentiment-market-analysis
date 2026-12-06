"""Execute notebook code cells offline and persist standard Jupyter outputs.
Uses IPython shell, not nbclient; figures are captured explicitly.
"""
import base64, contextlib, io, json
from pathlib import Path
from IPython.core.interactiveshell import InteractiveShell
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def execute(path):
    path = Path(path)
    nb = json.loads(path.read_text(encoding='utf-8'))
    from traitlets.config import Config
    config = Config()
    config.HistoryManager.enabled = False
    shell = InteractiveShell.instance(config=config)
    for count, cell in enumerate((c for c in nb['cells'] if c['cell_type']=='code'), 1):
        buf = io.StringIO(); err = io.StringIO(); outputs = []
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            result = shell.run_cell(''.join(cell['source']), store_history=False)
        if buf.getvalue(): outputs.append(dict(output_type='stream',name='stdout',text=buf.getvalue()))
        if err.getvalue(): outputs.append(dict(output_type='stream',name='stderr',text=err.getvalue()))
        for number in plt.get_fignums():
            image = io.BytesIO(); plt.figure(number).savefig(image,format='png',bbox_inches='tight'); plt.close(number)
            outputs.append(dict(output_type='display_data',metadata={},data={'image/png':base64.b64encode(image.getvalue()).decode()}))
        cell.update(execution_count=count,outputs=outputs)
        if not result.success:
            raise RuntimeError(f'Cell {count} failed: {buf.getvalue()} {result.error_in_exec or result.error_before_exec}')
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')

if __name__=='__main__':
    import sys
    execute(sys.argv[1])
