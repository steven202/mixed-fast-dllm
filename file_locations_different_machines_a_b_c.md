
llada-1.5:(后续删除，只剩32个自己用的脚本）
● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_gsm8k_s256.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_gsm8k_s256.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada
       5 mkdir -p $TD/evals_results_20260506/multi-stage/s256                                                                                                                                   
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=256,steps=256,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=stability_aware"
       7 echo "=== LLaDA-1.5 multi-stage GSM8K 256/32 ALL ==="                                                                                                                                  
       8 out=$TD/evals_results_20260506/multi-stage/s256/llada15_gsm8k-s256-all                                                                                                                 
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks gsm8k --num_fewshot 5 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_ms_gsm8k_s256.log
      10 cp /tmp/eval_l15_ms_gsm8k_s256.log $out.log                                                                                                                                            
      11 echo "=== DONE ==="                                                                                                                                                                    
                                                                                                                                                                                                
● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_humaneval_s256.sh)                                                                                  
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_humaneval_s256.sh                                                                    
       1 #!/bin/bash                                                                                                                                                                            
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1                                                                                   
       3 cd /tmp                                                                                                                                                                                
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada                                                                                                                              
       5 mkdir -p $TD/evals_results_20260506/multi-stage/s256                                                                                                                                   
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=256,steps=256,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=stability_aware"      
       7 echo "=== LLaDA-1.5 multi-stage HumanEval 256/32 ALL ==="                                                                                                                              
       8 out=$TD/evals_results_20260506/multi-stage/s256/llada15_humaneval-s256-all                                                                                                             
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks humaneval --num_fewshot 0 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_ms_he_s256.log
      10 cp /tmp/eval_l15_ms_he_s256.log $out.log                                                                                                                                               
      11 echo "=== DONE ==="                                                                                                                                                                    
                                                                                                                                                                                                
● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_math500_s256.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_math500_s256.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada
       5 mkdir -p $TD/evals_results_20260506/multi-stage/s256
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=256,steps=256,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=stability_aware"
       7 echo "=== LLaDA-1.5 multi-stage Math500 256/32 ALL ==="                                                                                                                                
       8 out=$TD/evals_results_20260506/multi-stage/s256/llada15_math500-s256-all
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks minerva_math500 --num_fewshot 4 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_ms_m500_s256.log
      10 cp /tmp/eval_l15_ms_m500_s256.log $out.log                                                                                                                                             
      11 echo "=== DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_mbpp_s256.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_mbpp_s256.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada
       5 mkdir -p $TD/evals_results_20260506/multi-stage/s256                                                                                                                                   
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=256,steps=256,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=stability_aware"
       7 echo "=== LLaDA-1.5 multi-stage MBPP 256/32 ALL ==="                                                                                                                                   
       8 out=$TD/evals_results_20260506/multi-stage/s256/llada15_mbpp-s256-all                                                                                                                  
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks mbpp --num_fewshot 3 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_ms_mbpp_s256.log
      10 cp /tmp/eval_l15_ms_mbpp_s256.log $out.log
      11 echo "=== DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_uzpv2_gsm8k_s512.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_uzpv2_gsm8k_s512.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1
       3 cd /tmp                                                                                                                                                                                
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada
       5 mkdir -p $TD/evals_results_20260506/uzp_v2/s512                                                                                                                                        
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=512,steps=512,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=uzp_v2"               
       7 echo "=== LLaDA-1.5 uzp_v2 GSM8K 512/32 ALL ==="
       8 out=$TD/evals_results_20260506/uzp_v2/s512/llada15_gsm8k-s512-all
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks gsm8k --num_fewshot 5 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_uzpv2_gsm8k_s512.log
      10 cp /tmp/eval_l15_uzpv2_gsm8k_s512.log $out.log
      11 echo "=== DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_uzpv2_humaneval_s512.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_uzpv2_humaneval_s512.sh
       1 #!/bin/bash                                                                                                                                                                            
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1
       3 cd /tmp                                                                                                                                                                                
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada                                                                                                                              
       5 mkdir -p $TD/evals_results_20260506/uzp_v2/s512
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=512,steps=512,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=uzp_v2"
       7 echo "=== LLaDA-1.5 uzp_v2 HumanEval 512/32 ALL ==="
       8 out=$TD/evals_results_20260506/uzp_v2/s512/llada15_humaneval-s512-all
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks humaneval --num_fewshot 0 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_uzpv2_he_s512.log
      10 cp /tmp/eval_l15_uzpv2_he_s512.log $out.log
      11 echo "=== DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_uzpv2_math500_s512.sh)                                                                                 
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_uzpv2_math500_s512.sh
       1 #!/bin/bash                                                                                                                                                                            
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1                                                                                   
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada
       5 mkdir -p $TD/evals_results_20260506/uzp_v2/s512
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=512,steps=512,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=uzp_v2"
       7 echo "=== LLaDA-1.5 uzp_v2 Math500 512/32 ALL ==="
       8 out=$TD/evals_results_20260506/uzp_v2/s512/llada15_math500-s512-all
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks minerva_math500 --num_fewshot 4 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_uzpv2_m500_s512.log
      10 cp /tmp/eval_l15_uzpv2_m500_s512.log $out.log
      11 echo "=== DONE ==="                                                                                                                                                                    

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_uzpv2_mbpp_s512.sh)                                                                                    
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_uzpv2_mbpp_s512.sh                                                                      
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada
       5 mkdir -p $TD/evals_results_20260506/uzp_v2/s512
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=512,steps=512,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=uzp_v2"
       7 echo "=== LLaDA-1.5 uzp_v2 MBPP 512/32 ALL ==="
       8 out=$TD/evals_results_20260506/uzp_v2/s512/llada15_mbpp-s512-all
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks mbpp --num_fewshot 3 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_uzpv2_mbpp_s512.log
      10 cp /tmp/eval_l15_uzpv2_mbpp_s512.log $out.log
      11 echo "=== DONE ==="                                                                                                                                                                    
                                                                                                                                                                                                
∴ Thinking…

  Now I need to create the remaining 12 scripts (conf_v2 512/32 and multi-stage 512/32, 4 each = 8). Wait, I already created:
  - uzp_v2 256/32: 4 scripts
  - uzp_v2 512/32: 4 scripts
  - conf_v2 256/32: 4 scripts
  - multi-stage 256/32: 4 scripts

  Still need:                                                                                                                                                                                   
  - conf_v2 512/32: 4 scripts
  - multi-stage 512/32: 4 scripts                                                                                                                                                               
                                                                                                                                                                                                
  That's 8 more scripts. Let me create them now.

● 继续创建剩余 conf_v2 和 multi-stage 的 512/32 脚本。

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_cv2_gsm8k_s512.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_cv2_gsm8k_s512.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada
       5 mkdir -p $TD/evals_results_20260506/conf_v2/s512                                                                                                                                       
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=512,steps=512,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=confidence_scaled"
       7 echo "=== LLaDA-1.5 conf_v2 GSM8K 512/32 ALL ==="                                                                                                                                      
       8 out=$TD/evals_results_20260506/conf_v2/s512/llada15_gsm8k-s512-all                                                                                                                     
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks gsm8k --num_fewshot 5 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_cv2_gsm8k_s512.log
      10 cp /tmp/eval_l15_cv2_gsm8k_s512.log $out.log                                                                                                                                           
      11 echo "=== DONE ==="                                                                                                                                                                    
                                                                                                                                                                                                
● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_cv2_humaneval_s512.sh)                                                                                 
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_cv2_humaneval_s512.sh                                                                   
       1 #!/bin/bash                                                                                                                                                                            
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1                                                                                   
       3 cd /tmp                                                                                                                                                                                
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada                                                                                                                              
       5 mkdir -p $TD/evals_results_20260506/conf_v2/s512                                                                                                                                       
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=512,steps=512,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=confidence_scaled"    
       7 echo "=== LLaDA-1.5 conf_v2 HumanEval 512/32 ALL ==="                                                                                                                                  
       8 out=$TD/evals_results_20260506/conf_v2/s512/llada15_humaneval-s512-all                                                                                                                 
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks humaneval --num_fewshot 0 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_cv2_he_s512.log
      10 cp /tmp/eval_l15_cv2_he_s512.log $out.log                                                                                                                                              
      11 echo "=== DONE ==="                                                                                                                                                                    
                                                                                                                                                                                                
● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_cv2_math500_s512.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_cv2_math500_s512.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada
       5 mkdir -p $TD/evals_results_20260506/conf_v2/s512
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=512,steps=512,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=confidence_scaled"
       7 echo "=== LLaDA-1.5 conf_v2 Math500 512/32 ALL ==="                                                                                                                                    
       8 out=$TD/evals_results_20260506/conf_v2/s512/llada15_math500-s512-all
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks minerva_math500 --num_fewshot 4 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_cv2_m500_s512.log
      10 cp /tmp/eval_l15_cv2_m500_s512.log $out.log                                                                                                                                            
      11 echo "=== DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_cv2_mbpp_s512.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_cv2_mbpp_s512.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada
       5 mkdir -p $TD/evals_results_20260506/conf_v2/s512                                                                                                                                       
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=512,steps=512,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=confidence_scaled"
       7 echo "=== LLaDA-1.5 conf_v2 MBPP 512/32 ALL ==="                                                                                                                                       
       8 out=$TD/evals_results_20260506/conf_v2/s512/llada15_mbpp-s512-all                                                                                                                      
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks mbpp --num_fewshot 3 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_cv2_mbpp_s512.log
      10 cp /tmp/eval_l15_cv2_mbpp_s512.log $out.log
      11 echo "=== DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_gsm8k_s512.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_gsm8k_s512.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1
       3 cd /tmp                                                                                                                                                                                
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada
       5 mkdir -p $TD/evals_results_20260506/multi-stage/s512                                                                                                                                   
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=512,steps=512,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=stability_aware"      
       7 echo "=== LLaDA-1.5 multi-stage GSM8K 512/32 ALL ==="
       8 out=$TD/evals_results_20260506/multi-stage/s512/llada15_gsm8k-s512-all
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks gsm8k --num_fewshot 5 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_ms_gsm8k_s512.log
      10 cp /tmp/eval_l15_ms_gsm8k_s512.log $out.log
      11 echo "=== DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_humaneval_s512.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_humaneval_s512.sh
       1 #!/bin/bash                                                                                                                                                                            
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1
       3 cd /tmp                                                                                                                                                                                
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada                                                                                                                              
       5 mkdir -p $TD/evals_results_20260506/multi-stage/s512
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=512,steps=512,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=stability_aware"
       7 echo "=== LLaDA-1.5 multi-stage HumanEval 512/32 ALL ==="
       8 out=$TD/evals_results_20260506/multi-stage/s512/llada15_humaneval-s512-all
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks humaneval --num_fewshot 0 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_ms_he_s512.log
      10 cp /tmp/eval_l15_ms_he_s512.log $out.log
      11 echo "=== DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_math500_s512.sh)                                                                                    
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_math500_s512.sh
       1 #!/bin/bash                                                                                                                                                                            
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1                                                                                   
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada
       5 mkdir -p $TD/evals_results_20260506/multi-stage/s512
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=512,steps=512,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=stability_aware"
       7 echo "=== LLaDA-1.5 multi-stage Math500 512/32 ALL ==="
       8 out=$TD/evals_results_20260506/multi-stage/s512/llada15_math500-s512-all
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks minerva_math500 --num_fewshot 4 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_ms_m500_s512.log
      10 cp /tmp/eval_l15_ms_m500_s512.log $out.log
      11 echo "=== DONE ==="                                                                                                                                                                    

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_mbpp_s512.sh)                                                                                       
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l15_ms_mbpp_s512.sh                                                                         
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada
       5 mkdir -p $TD/evals_results_20260506/multi-stage/s512
       6 BASE="model_path=GSAI-ML/LLaDA-1.5,gen_length=512,steps=512,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True,tidal=True,tidal_method=stability_aware"
       7 echo "=== LLaDA-1.5 multi-stage MBPP 512/32 ALL ==="
       8 out=$TD/evals_results_20260506/multi-stage/s512/llada15_mbpp-s512-all
       9 accelerate launch --num_processes=1 $TD/eval_tidal.py --tasks mbpp --num_fewshot 3 --model llada_dist --model_args ${BASE} --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/eval_l15_ms_mbpp_s512.log
      10 cp /tmp/eval_l15_ms_mbpp_s512.log $out.log
      11 echo "=== DONE ==="


dream locations:
∴ Thinking…
                                                                                                                                                                                                                      
  Good. Now let me create all 16 scripts. I'll write them in parallel batches to be efficient.
                                                                                                                                                                                                                      
  Let me think about the script naming:                                                                                                                                                                               
  - full256_baseline_gsm8k.sh, full256_baseline_rest.sh (Fast-dLLM)                                                                                                                                                   
  - full256_uzpv2_gsm8k.sh, full256_uzpv2_rest.sh (tidal2)                                                                                                                                                            
  - full256_cv2_gsm8k.sh, full256_cv2_rest.sh (tidal2)
  - full256_ms_gsm8k.sh, full256_ms_rest.sh (tidal2)                                                                                                                                                                  
  - full512_baseline_gsm8k.sh, full512_baseline_rest.sh (Fast-dLLM)                                                                                                                                                   
  - full512_uzpv2_gsm8k.sh, full512_uzpv2_rest.sh (tidal2)                                                                                                                                                            
  - full512_cv2_gsm8k.sh, full512_cv2_rest.sh (tidal2)                                                                                                                                                                
  - full512_ms_gsm8k.sh, full512_ms_rest.sh (tidal2)                                                                                                                                                                  

  Baseline scripts go to Fast-dLLM/dream/scripts/eval_20260506/                                                                                                                                                       
  TIDAL scripts go to tidal2/dream/scripts/eval_20260506/

  For baseline scripts, FD=Fast-dLLM/dream, method=confidence_threshold
  For TIDAL scripts, TD=tidal2/dream, method=uzp_v2/confidence_scaled/stability_aware

  Let me write all 16 scripts now.

● 现在并行创建所有 16 个 bash scripts。

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/dream/scripts/eval_20260506/full256_baseline_gsm8k.sh)
  ⎿  Wrote 12 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/dream/scripts/eval_20260506/full256_baseline_gsm8k.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 FD=/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/dream
       5 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2                                                                                                                                                          
       6 mkdir -p $FD/evals_results_0606/full256/baseline
       7 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=confidence_threshold,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True" 
       8 echo "=== GPU$1: Dream baseline GSM8K 256/32 ==="                                                                                                                                                            
       9 out=$FD/evals_results_0606/full256/baseline/dream_gsm8k-s256-all                                                                                                                                             
      10 accelerate launch $FD/eval.py --model dream --model_args ${BASE} --tasks gsm8k --num_fewshot 5 --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/d256_bl_g.log       
      11 cp /tmp/d256_bl_g.log $out.log                                                                                                                                                                               
      12 echo "=== GPU$1 DONE ==="                                                                                                                                                                                    
                                                                                                                                                                                                                      
● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/dream/scripts/eval_20260506/full256_baseline_rest.sh)                                                                                                     
  ⎿  Wrote 17 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/dream/scripts/eval_20260506/full256_baseline_rest.sh                                                                                       
       1 #!/bin/bash                                                                                                                                                                                                  
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1                                                                                 
       3 cd /tmp                                                                                                                                                                                                      
       4 FD=/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/dream
       5 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2
       6 mkdir -p $FD/evals_results_0606/full256/baseline
       7 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=confidence_threshold,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True"
       8 BASE_ESC="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=confidence_threshold,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True,escape_until=true"
       9 echo "=== GPU$1: Dream baseline HE+M500+MBPP 256/32 ==="
      10 for ds in "humaneval 0" "minerva_math500 4" "mbpp 3"; do
      11   set -- $ds; task=$1; fs=$2; out=$FD/evals_results_0606/full256/baseline/dream_${task}-s256-all
      12   ma=$BASE; case $task in humaneval|mbpp) ma=$BASE_ESC ;; esac
      13   echo "--- $task ---"                                                                                                                                                                                       
      14   accelerate launch $FD/eval.py --model dream --model_args ${ma} --tasks $task --num_fewshot $fs --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/d256_bl_${task}.log
      15   cp /tmp/d256_bl_${task}.log $out.log                                                                                                                                                                       
      16 done                                                                                                                                                                                                         
      17 echo "=== GPU$1 DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/dream/scripts/eval_20260506/full512_baseline_gsm8k.sh)
  ⎿  Wrote 12 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/dream/scripts/eval_20260506/full512_baseline_gsm8k.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 FD=/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/dream
       5 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2
       6 mkdir -p $FD/evals_results_0606/full512/baseline
       7 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=512,diffusion_steps=512,block_length=32,add_bos_token=true,alg=confidence_threshold,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True"
       8 echo "=== GPU$1: Dream baseline GSM8K 512/32 ==="
       9 out=$FD/evals_results_0606/full512/baseline/dream_gsm8k-s512-all
      10 accelerate launch $FD/eval.py --model dream --model_args ${BASE} --tasks gsm8k --num_fewshot 5 --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/d512_bl_g.log
      11 cp /tmp/d512_bl_g.log $out.log                                                                                                                                                                               
      12 echo "=== GPU$1 DONE ==="
                                                                                                                                                                                                                      
● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/dream/scripts/eval_20260506/full512_baseline_rest.sh)                                                                                                     
  ⎿  Wrote 17 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/dream/scripts/eval_20260506/full512_baseline_rest.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 FD=/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/dream
       5 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2
       6 mkdir -p $FD/evals_results_0606/full512/baseline
       7 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=512,diffusion_steps=512,block_length=32,add_bos_token=true,alg=confidence_threshold,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True"
       8 BASE_ESC="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=512,diffusion_steps=512,block_length=32,add_bos_token=true,alg=confidence_threshold,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True,escape_until=true"
       9 echo "=== GPU$1: Dream baseline HE+M500+MBPP 512/32 ==="                                                                                                                                                     
      10 for ds in "humaneval 0" "minerva_math500 4" "mbpp 3"; do
      11   set -- $ds; task=$1; fs=$2; out=$FD/evals_results_0606/full512/baseline/dream_${task}-s512-all                                                                                                             
      12   ma=$BASE; case $task in humaneval|mbpp) ma=$BASE_ESC ;; esac                                                                                                                                               
      13   echo "--- $task ---"
      14   accelerate launch $FD/eval.py --model dream --model_args ${ma} --tasks $task --num_fewshot $fs --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/d512_bl_${task}.log
      15   cp /tmp/d512_bl_${task}.log $out.log
      16 done
      17 echo "=== GPU$1 DONE ==="

∴ Thinking…

  Good, baseline scripts are done. Now let me create the TIDAL method scripts for 256/32 and 512/32.

● Baseline scripts 完成。现在创建 TIDAL 方法（uzp_v2, conf_v2, multi-stage）的脚本。

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_uzpv2_gsm8k.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_uzpv2_gsm8k.sh
       1 #!/bin/bash                                                                                                                                                                                                  
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
       3 cd /tmp                                                                                                                                                                                                      
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream                                                                                                                                                    
       5 mkdir -p $TD/evals_results_0606/full256/uzpv2                                                                                                                                                                
       6 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=uzp_v2,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True,dtype=bfloat16"
       7 echo "=== GPU$1: Dream uzp_v2 GSM8K 256/32 ==="                                                                                                                                                              
       8 out=$TD/evals_results_0606/full256/uzpv2/dream_gsm8k-s256-all                                                                                                                                                
       9 accelerate launch $TD/eval.py --model dream --model_args ${BASE} --tasks gsm8k --num_fewshot 5 --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/d256_uzp_g.log      
      10 cp /tmp/d256_uzp_g.log $out.log                                                                                                                                                                              
      11 echo "=== GPU$1 DONE ==="                                                                                                                                                                                    
                                                                                                                                                                                                                      
● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_uzpv2_rest.sh)                                                                                                           
  ⎿  Wrote 16 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_uzpv2_rest.sh                                                                                             
       1 #!/bin/bash                                                                                                                                                                                                  
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1                                                                                 
       3 cd /tmp                                                                                                                                                                                                      
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream                                                                                                                                                    
       5 mkdir -p $TD/evals_results_0606/full256/uzpv2
       6 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=uzp_v2,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True,dtype=bfloat16"
       7 BASE_ESC="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=uzp_v2,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True,dtype=bfloat16,escape_until=true"
       8 echo "=== GPU$1: Dream uzp_v2 HE+M500+MBPP 256/32 ==="
       9 for ds in "humaneval 0" "minerva_math500 4" "mbpp 3"; do
      10   set -- $ds; task=$1; fs=$2; out=$TD/evals_results_0606/full256/uzpv2/dream_${task}-s256-all
      11   ma=$BASE; case $task in humaneval|mbpp) ma=$BASE_ESC ;; esac
      12   echo "--- $task ---"
      13   accelerate launch $TD/eval.py --model dream --model_args ${ma} --tasks $task --num_fewshot $fs --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/d256_uzp_${task}.log
      14   cp /tmp/d256_uzp_${task}.log $out.log
      15 done                                                                                                                                                                                                         
      16 echo "=== GPU$1 DONE ==="                                                                                                                                                                                    

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_cv2_gsm8k.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_cv2_gsm8k.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream
       5 mkdir -p $TD/evals_results_0606/full256/cv2
       6 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=confidence_scaled,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True,dtype=bfloat16"
       7 echo "=== GPU$1: Dream conf_v2 GSM8K 256/32 ==="
       8 out=$TD/evals_results_0606/full256/cv2/dream_gsm8k-s256-all
       9 accelerate launch $TD/eval.py --model dream --model_args ${BASE} --tasks gsm8k --num_fewshot 5 --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/d256_cv2_g.log
      10 cp /tmp/d256_cv2_g.log $out.log
      11 echo "=== GPU$1 DONE ==="                                                                                                                                                                                    

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_cv2_rest.sh)                                                                                                             
  ⎿  Wrote 16 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_cv2_rest.sh                                                                                               
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream
       5 mkdir -p $TD/evals_results_0606/full256/cv2
       6 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=confidence_scaled,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True,dtype=bfloat16"
       7 BASE_ESC="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=confidence_scaled,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True,dtype=bfloat16,escape_until=true"
       8 echo "=== GPU$1: Dream conf_v2 HE+M500+MBPP 256/32 ==="
       9 for ds in "humaneval 0" "minerva_math500 4" "mbpp 3"; do                                                                                                                                                     
      10   set -- $ds; task=$1; fs=$2; out=$TD/evals_results_0606/full256/cv2/dream_${task}-s256-all
      11   ma=$BASE; case $task in humaneval|mbpp) ma=$BASE_ESC ;; esac                                                                                                                                               
      12   echo "--- $task ---"                                                                                                                                                                                       
      13   accelerate launch $TD/eval.py --model dream --model_args ${ma} --tasks $task --num_fewshot $fs --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/d256_cv2_${task}.log
      14   cp /tmp/d256_cv2_${task}.log $out.log
      15 done
       6 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=uzp_v2,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True,dty
     pe=bfloat16"
       7 BASE_ESC="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=uzp_v2,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True
     ,dtype=bfloat16,escape_until=true"
       8 echo "=== GPU$1: Dream uzp_v2 HE+M500+MBPP 256/32 ==="
       9 for ds in "humaneval 0" "minerva_math500 4" "mbpp 3"; do
      10   set -- $ds; task=$1; fs=$2; out=$TD/evals_results_0606/full256/uzpv2/dream_${task}-s256-all
      11   ma=$BASE; case $task in humaneval|mbpp) ma=$BASE_ESC ;; esac
      12   echo "--- $task ---"
      13   accelerate launch $TD/eval.py --model dream --model_args ${ma} --tasks $task --num_fewshot $fs --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee
     /tmp/d256_uzp_${task}.log
      14   cp /tmp/d256_uzp_${task}.log $out.log
      15 done
      16 echo "=== GPU$1 DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_cv2_gsm8k.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_cv2_gsm8k.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream
       5 mkdir -p $TD/evals_results_0606/full256/cv2
       6 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=confidence_scaled,threshold=0.9,use_cache=true,dual_cache=true,show_spe
     ed=True,dtype=bfloat16"
       7 echo "=== GPU$1: Dream conf_v2 GSM8K 256/32 ==="
       8 out=$TD/evals_results_0606/full256/cv2/dream_gsm8k-s256-all
       9 accelerate launch $TD/eval.py --model dream --model_args ${BASE} --tasks gsm8k --num_fewshot 5 --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee
     /tmp/d256_cv2_g.log
      10 cp /tmp/d256_cv2_g.log $out.log
      11 echo "=== GPU$1 DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_cv2_rest.sh)
  ⎿  Wrote 16 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_cv2_rest.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream
       5 mkdir -p $TD/evals_results_0606/full256/cv2
       6 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=confidence_scaled,threshold=0.9,use_cache=true,dual_cache=true,show_spe
     ed=True,dtype=bfloat16"
       7 BASE_ESC="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=confidence_scaled,threshold=0.9,use_cache=true,dual_cache=true,show
     _speed=True,dtype=bfloat16,escape_until=true"
       8 echo "=== GPU$1: Dream conf_v2 HE+M500+MBPP 256/32 ==="
       9 for ds in "humaneval 0" "minerva_math500 4" "mbpp 3"; do
      10   set -- $ds; task=$1; fs=$2; out=$TD/evals_results_0606/full256/cv2/dream_${task}-s256-all
      11   ma=$BASE; case $task in humaneval|mbpp) ma=$BASE_ESC ;; esac
      12   echo "--- $task ---"
      13   accelerate launch $TD/eval.py --model dream --model_args ${ma} --tasks $task --num_fewshot $fs --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee
     /tmp/d256_cv2_${task}.log
      14   cp /tmp/d256_cv2_${task}.log $out.log
      15 done
      16 echo "=== GPU$1 DONE ==="

∴ Thinking…

  Now let me continue with multi-stage and 512/32 scripts.

● 继续创建 multi-stage 和所有 512/32 的 TIDAL scripts。

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_ms_gsm8k.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_ms_gsm8k.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream
       5 mkdir -p $TD/evals_results_0606/full256/ms
       6 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=stability_aware,threshold=0.9,use_cache=true,dual_cache=true,show_speed
     =True,dtype=bfloat16"
       7 echo "=== GPU$1: Dream multi-stage GSM8K 256/32 ==="
       8 out=$TD/evals_results_0606/full256/ms/dream_gsm8k-s256-all
       9 accelerate launch $TD/eval.py --model dream --model_args ${BASE} --tasks gsm8k --num_fewshot 5 --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee
     /tmp/d256_ms_g.log
      10 cp /tmp/d256_ms_g.log $out.log
      11 echo "=== GPU$1 DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_ms_rest.sh)
  ⎿  Wrote 16 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full256_ms_rest.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream
       5 mkdir -p $TD/evals_results_0606/full256/ms
       6 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=stability_aware,threshold=0.9,use_cache=true,dual_cache=true,show_spe
         ed=True,dtype=bfloat16"
       7 BASE_ESC="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,block_length=32,add_bos_token=true,alg=stability_aware,threshold=0.9,use_cache=true,dual_cache=true,show
         _speed=True,dtype=bfloat16,escape_until=true"
       8 echo "=== GPU$1: Dream multi-stage HE+M500+MBPP 256/32 ==="
       9 for ds in "humaneval 0" "minerva_math500 4" "mbpp 3"; do
      10   set -- $ds; task=$1; fs=$2; out=$TD/evals_results_0606/full256/ms/dream_${task}-s256-all
      11   ma=$BASE; case $task in humaneval|mbpp) ma=$BASE_ESC ;; esac
      12   echo "--- $task ---"
      13   accelerate launch $TD/eval.py --model dream --model_args ${ma} --tasks $task --num_fewshot $fs --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/d256
         _ms_${task}.log
      14   cp /tmp/d256_ms_${task}.log $out.log
      15 done
      16 echo "=== GPU$1 DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full512_uzpv2_gsm8k.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full512_uzpv2_gsm8k.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream
       5 mkdir -p $TD/evals_results_0606/full512/uzpv2
       6 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=512,diffusion_steps=512,block_length=32,add_bos_token=true,alg=uzp_v2,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True,d
         type=bfloat16"
       7 echo "=== GPU$1: Dream uzp_v2 GSM8K 512/32 ==="
       8 out=$TD/evals_results_0606/full512/uzpv2/dream_gsm8k-s512-all
       9 accelerate launch $TD/eval.py --model dream --model_args ${BASE} --tasks gsm8k --num_fewshot 5 --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/d512_u
         zp_g.log
      10 cp /tmp/d512_uzp_g.log $out.log
      11 echo "=== GPU$1 DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full512_uzpv2_rest.sh)
  ⎿  Wrote 16 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full512_uzpv2_rest.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream
       5 mkdir -p $TD/evals_results_0606/full512/uzpv2
       6 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=512,diffusion_steps=512,block_length=32,add_bos_token=true,alg=uzp_v2,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True,d
         type=bfloat16"
       7 BASE_ESC="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=512,diffusion_steps=512,block_length=32,add_bos_token=true,alg=uzp_v2,threshold=0.9,use_cache=true,dual_cache=true,show_speed=Tr
         ue,dtype=bfloat16,escape_until=true"
       8 echo "=== GPU$1: Dream uzp_v2 HE+M500+MBPP 512/32 ==="
       9 for ds in "humaneval 0" "minerva_math500 4" "mbpp 3"; do
      10   set -- $ds; task=$1; fs=$2; out=$TD/evals_results_0606/full512/uzpv2/dream_${task}-s512-all
      11   ma=$BASE; case $task in humaneval|mbpp) ma=$BASE_ESC ;; esac
      12   echo "--- $task ---"
      13   accelerate launch $TD/eval.py --model dream --model_args ${ma} --tasks $task --num_fewshot $fs --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/d512
         _uzp_${task}.log
      14   cp /tmp/d512_uzp_${task}.log $out.log
      15 done
      16 echo "=== GPU$1 DONE ==="

∴ Thinking…

  Now I need the remaining 512/32 scripts: cv2, ms. And also I realize I already wrote the uzpv2 512 scripts. Let me write the remaining 4 scripts (cv2 gsm8k, cv2 rest, ms gsm8k, ms rest for 512/32).

● 最后4个 — 512/32 的 cv2 和 ms。

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full512_cv2_gsm8k.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full512_cv2_gsm8k.sh
       1 #!/bin/bash

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full512_cv2_rest.sh)
  ⎿  Wrote 16 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full512_cv2_rest.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream
       5 mkdir -p $TD/evals_results_0606/full512/cv2
       6 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=512,diffusion_steps=512,block_length=32,add_bos_token=true,alg=confidence_scaled,threshold=0.9,use_cache=true,dual_cache=true,show_s
         peed=True,dtype=bfloat16"
       7 BASE_ESC="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=512,diffusion_steps=512,block_length=32,add_bos_token=true,alg=confidence_scaled,threshold=0.9,use_cache=true,dual_cache=true,sh
         ow_speed=True,dtype=bfloat16,escape_until=true"
       8 echo "=== GPU$1: Dream conf_v2 HE+M500+MBPP 512/32 ==="
       9 for ds in "humaneval 0" "minerva_math500 4" "mbpp 3"; do
      10   set -- $ds; task=$1; fs=$2; out=$TD/evals_results_0606/full512/cv2/dream_${task}-s512-all
      11   ma=$BASE; case $task in humaneval|mbpp) ma=$BASE_ESC ;; esac
      12   echo "--- $task ---"
      13   accelerate launch $TD/eval.py --model dream --model_args ${ma} --tasks $task --num_fewshot $fs --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/d512
         _cv2_${task}.log
      14   cp /tmp/d512_cv2_${task}.log $out.log
      15 done
         _cv2_${task}.log
      14   cp /tmp/d512_cv2_${task}.log $out.log
      15 done
      16 echo "=== GPU$1 DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full512_ms_gsm8k.sh)
  ⎿  Wrote 11 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full512_ms_gsm8k.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream
       5 mkdir -p $TD/evals_results_0606/full512/ms
       6 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=512,diffusion_steps=512,block_length=32,add_bos_token=true,alg=stability_aware,threshold=0.9,use_cache=true,dual_cache=true,show_spe
         ed=True,dtype=bfloat16"
       7 echo "=== GPU$1: Dream multi-stage GSM8K 512/32 ==="
       8 out=$TD/evals_results_0606/full512/ms/dream_gsm8k-s512-all
       9 accelerate launch $TD/eval.py --model dream --model_args ${BASE} --tasks gsm8k --num_fewshot 5 --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee /tmp/d512_m
         s_g.log
      10 cp /tmp/d512_ms_g.log $out.log
      11 echo "=== GPU$1 DONE ==="

● Write(/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full512_ms_rest.sh)
  ⎿  Wrote 16 lines to /home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream/scripts/eval_20260506/full512_ms_rest.sh
       1 #!/bin/bash
       2 export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=$1 PYTHONUNBUFFERED=1
       3 cd /tmp
       4 TD=/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/dream
       5 mkdir -p $TD/evals_results_0606/full512/ms
       6 BASE="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=512,diffusion_steps=512,block_length=32,add_bos_token=true,alg=stability_aware,threshold=0.9,use_cache=true,dual_cache=true,show_speed=True,d
     type=bfloat16"
       7 BASE_ESC="pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=512,diffusion_steps=512,block_length=32,add_bos_token=true,alg=stability_aware,threshold=0.9,use_cache=true,dual_cache=true,show_speed=Tr
     ue,dtype=bfloat16,escape_until=true"
       8 echo "=== GPU$1: Dream multi-stage HE+M500+MBPP 512/32 ==="
       9 for ds in "humaneval 0" "minerva_math500 4" "mbpp 3"; do
      10   set -- $ds; task=$1; fs=$2; out=$TD/evals_results_0606/full512/ms/dream_${task}-s512-all
      11   ma=$BASE; case $task in humaneval|mbpp) ma=$BASE_ESC ;; esac
      12   echo "--- $task ---"
      13   accelerate launch $TD/eval.py --model dream --model_args ${ma} --tasks $task --num_fewshot $fs --batch_size 1 --output_path $out --log_samples --confirm_run_unsafe_code 2>&1 | tee
     /tmp/d512_ms_${task}.log
      14   cp /tmp/d512_ms_${task}.log $out.log
      15 done
      16 echo "=== GPU$1 DONE ==="

llada8b locations:
● Write(/tmp/run_batch.py)
  ⎿  Wrote 89 lines to /tmp/run_batch.py
       1 #!/usr/bin/env python3
       2 """Launch LLaDA-8B experiments in batches across 8 GPUs."""
       3 import subprocess, time, sys, os                                                                                                                                               
       4 from collections import deque
       5                                                                                                                                                                                
       6 SCRIPTS = [                                                                                                                                                                    
       7     # s256 experiments (16 scripts)                                                                                                                                            
       8     ("/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/llada/scripts/eval_20260506/l8b_baseline_gsm8k_s256.sh", 0, "baseline_gsm8k_s256"),                                  
       9     ("/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/llada/scripts/eval_20260506/l8b_baseline_humaneval_s256.sh", 0, "baseline_he_s256"),                                 
      10     ("/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/llada/scripts/eval_20260506/l8b_baseline_math500_s256.sh", 0, "baseline_math500_s256"),                              
      11     ("/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/llada/scripts/eval_20260506/l8b_baseline_mbpp_s256.sh", 0, "baseline_mbpp_s256"),
      12     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_uzpv2_gsm8k_s256.sh", 0, "uzpv2_gsm8k_s256"),
      13     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_uzpv2_humaneval_s256.sh", 0, "uzpv2_he_s256"),
      14     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_uzpv2_math500_s256.sh", 0, "uzpv2_math500_s256"),
      15     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_uzpv2_mbpp_s256.sh", 0, "uzpv2_mbpp_s256"),
      16     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_cv2_gsm8k_s256.sh", 0, "cv2_gsm8k_s256"),
      17     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_cv2_humaneval_s256.sh", 0, "cv2_he_s256"),
      18     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_cv2_math500_s256.sh", 0, "cv2_math500_s256"),
      19     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_cv2_mbpp_s256.sh", 0, "cv2_mbpp_s256"),
      20     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_ms_gsm8k_s256.sh", 0, "ms_gsm8k_s256"),
      21     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_ms_humaneval_s256.sh", 0, "ms_he_s256"),
      22     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_ms_math500_s256.sh", 0, "ms_math500_s256"),
      23     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_ms_mbpp_s256.sh", 0, "ms_mbpp_s256"),
      24     # s512 experiments (16 scripts)
      25     ("/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/llada/scripts/eval_20260506/l8b_baseline_gsm8k_s512.sh", 0, "baseline_gsm8k_s512"),
      26     ("/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/llada/scripts/eval_20260506/l8b_baseline_humaneval_s512.sh", 0, "baseline_he_s512"),
      27     ("/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/llada/scripts/eval_20260506/l8b_baseline_math500_s512.sh", 0, "baseline_math500_s512"),
      28     ("/home/user/fast_dllm_h200/mixed_fast_dllm/Fast-dLLM/llada/scripts/eval_20260506/l8b_baseline_mbpp_s512.sh", 0, "baseline_mbpp_s512"),
      29     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_uzpv2_gsm8k_s512.sh", 0, "uzpv2_gsm8k_s512"),
      30     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_uzpv2_humaneval_s512.sh", 0, "uzpv2_he_s512"),
      31     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_uzpv2_math500_s512.sh", 0, "uzpv2_math500_s512"),
      32     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_uzpv2_mbpp_s512.sh", 0, "uzpv2_mbpp_s512"),
      33     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_cv2_gsm8k_s512.sh", 0, "cv2_gsm8k_s512"),
      34     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_cv2_humaneval_s512.sh", 0, "cv2_he_s512"),
      35     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_cv2_math500_s512.sh", 0, "cv2_math500_s512"),
      36     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_cv2_mbpp_s512.sh", 0, "cv2_mbpp_s512"),
      37     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_ms_gsm8k_s512.sh", 0, "ms_gsm8k_s512"),
      38     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_ms_humaneval_s512.sh", 0, "ms_he_s512"),
      39     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_ms_math500_s512.sh", 0, "ms_math500_s512"),
      40     ("/home/user/fast_dllm_h200/mixed_fast_dllm/tidal2/llada/scripts/eval_20260506/l8b_ms_mbpp_s512.sh", 0, "ms_mbpp_s512"),
      41 ]
      42
      43 NUM_GPUS = 8
      44 queue = deque(SCRIPTS)
      45 running = {}  # gpu_id -> (script, label, process)
      46
      47 def launch(gpu_id, script, label):
      48     env = os.environ.copy()
      49     env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
      50     print(f"[GPU {gpu_id}] Launching {label}...")
      51     p = subprocess.Popen(
      52         ["bash", script],
      53         env=env,
      54         stdout=subprocess.DEVNULL,
      55         stderr=subprocess.DEVNULL,
      56     )
      57     return p
      58
      59 print(f"Total scripts: {len(SCRIPTS)}, GPUs: {NUM_GPUS}")
      60 print("=" * 60)
      61
      62 # Launch initial batch
      63 for gpu in range(NUM_GPUS):
      64     if queue:
      65         script, _, label = queue.popleft()
      66         p = launch(gpu, script, label)
      67         running[gpu] = (script, label, p)
      68
      69 # Monitor and launch next
      70 while running:
      71     done = []
      72     for gpu, (script, label, p) in running.items():
      73         if p.poll() is not None:
      74             rc = p.returncode
      75             status = "OK" if rc == 0 else f"FAIL({rc})"
      76             print(f"[GPU {gpu}] DONE {label} -> {status}")
      77             done.append(gpu)
      78
      79     for gpu in done:
      80         del running[gpu]
      81         if queue:
      82             script, _, label = queue.popleft()
      83             p = launch(gpu, script, label)
      84             running[gpu] = (script, label, p)
      85
      86     time.sleep(10)
      87
      88 print("=" * 60)
      89 print("All experiments complete!")


