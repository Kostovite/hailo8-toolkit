import sys,traceback; A=sys.argv[1:]; sys.argv=sys.argv[:1]
import owncc,front,legal
n=front.load(A[0])
try: q=legal.run(front.L_(**n.__dict__),{"conv2":A[1]}); print([(k,x.inp) for k,x in q.L.items()])
except Exception: traceback.print_exc()
