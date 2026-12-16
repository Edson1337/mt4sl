# Run with `colab exec -s <session> -f setup/colab_exec.py --timeout 0` from your own machine.
# The notebook runs detached on the VM (log in Drive); this script only watches it, keeping Colab's kernel busy
# so the VM is not reclaimed as idle. If the connection drops, the run goes on: run this again to reattach.
import os, subprocess, time
LOG = '/content/drive/MyDrive/mt4sl/work_colab/run.log'
running = subprocess.run(['pgrep', '-f', 'nbconvert.*seed_validation'], capture_output=True).returncode == 0
if not running:
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    subprocess.Popen(f'nohup bash setup/colab_run.sh > {LOG} 2>&1', shell=True, cwd='/content/mt4sl',
                     env={**os.environ, 'GLOG_minloglevel': '2'}, start_new_session=True)  # survives this kernel
    print('started; log:', LOG, flush=True)
else:
    print('already running; reattached', flush=True)
time.sleep(5)
while subprocess.run(['pgrep', '-f', 'nbconvert.*seed_validation'], capture_output=True).returncode == 0:
    kp = '/content/drive/MyDrive/mt4sl/work_colab/keypoints'
    n = len(os.listdir(kp)) if os.path.isdir(kp) else 0
    tail = subprocess.run(['tail', '-n', '1', LOG], capture_output=True, text=True).stdout.strip()[-150:]
    print(time.strftime('%H:%M'), f'keypoints={n}', '|', tail, flush=True)
    time.sleep(60)
print('finished; last lines:', subprocess.run(['tail', '-n', '15', LOG], capture_output=True, text=True).stdout, flush=True)
