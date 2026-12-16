import datetime
import subprocess
import sys
import time

CMD = [sys.executable, "-u", "main.py", "--config", "./config/AASIST.conf"]
FAST_FAIL_SECONDS = 300
MAX_FAST_FAILS = 3


def log(msg):
    line = "[{}] {}".format(datetime.datetime.now().strftime("%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open("watchdog.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    fast_fails = 0
    while True:
        t0 = time.time()
        log("launching training")
        with open("train.log", "a", encoding="utf-8") as out, \
             open("train.err", "a", encoding="utf-8") as err:
            rc = subprocess.call(CMD, stdout=out, stderr=err)
        minutes = (time.time() - t0) / 60
        log("training exited rc={} after {:.1f} min".format(rc, minutes))
        if rc == 0:
            log("training completed successfully")
            return
        if minutes * 60 < FAST_FAIL_SECONDS:
            fast_fails += 1
            if fast_fails >= MAX_FAST_FAILS:
                log("3 consecutive fast failures, giving up (needs manual fix)")
                return
        else:
            fast_fails = 0
        log("restarting in 10s (resume from last checkpoint)")
        time.sleep(10)


if __name__ == "__main__":
    main()