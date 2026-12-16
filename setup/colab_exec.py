# Run with `colab exec -s <session> -f setup/colab_exec.py --timeout 0` from your own machine:
# the notebook runs on the VM while Colab's kernel stays busy, so the VM is not reclaimed as idle.
import subprocess
p = subprocess.Popen(['bash', 'setup/colab_run.sh'], cwd='/content/mt4sl',
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                     env={**__import__('os').environ, 'GLOG_minloglevel': '2'})  # hides MediaPipe's per-video warnings
for line in p.stdout:
    print(line, end='', flush=True)
print('exit code', p.wait())
