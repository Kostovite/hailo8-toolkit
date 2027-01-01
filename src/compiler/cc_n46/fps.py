"""fps.py HEF [batch..]: frames per second on the chip (hw_only, best of the tries that got a chip); a file with one context ignores the batch"""
import sys, subprocess, re, time, os; A = sys.argv[1:]
def fps(f, b):
    for i in range(12):
        r = subprocess.run(["timeout", "40", "hailortcli", "run", os.path.abspath(f), "-m", "hw_only", "-t", "4", "--batch-size", str(b), "-s", ("0000:03:00.0", "0000:02:00.0")[i % 2]], capture_output=True, text=True, cwd="/dev/shm/hailo_swarm/m2"); m = re.findall(r"FPS:\s*([\d.]+)", r.stdout + r.stderr)
        if m: return float(m[-1])
        time.sleep(3)
print("FPS", {b: fps(A[0], b) for b in ([int(z) for z in A[1:]] or (1, 8))})
