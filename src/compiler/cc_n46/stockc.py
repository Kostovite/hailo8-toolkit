"""stockc.py HAR OUT.hef: stock compile of a quantized net with the compression of the files switched off (readable for lcusteps.py)"""
import sys, os; os.chdir(sys.argv[3]); from hailo_sdk_client import ClientRunner
r = ClientRunner(hw_arch="hailo8", har=sys.argv[1]); r.load_model_script("hef_param(params_load_time_compression=disabled, should_compress_sequencer_data=False)\nallocator_param(timeout=2000000, splitter_timeout=2000000)\n", append=True) if "append" in ClientRunner.load_model_script.__code__.co_varnames else r.load_model_script("hef_param(params_load_time_compression=disabled, should_compress_sequencer_data=False)\nallocator_param(timeout=2000000, splitter_timeout=2000000)\n")
open(sys.argv[2], "wb").write(r.compile()); print("done")
