@echo off
rem design 102_249: h/2 mesh with one interior diagonal changed, then local h/4
cd /d %W%
if not exist peak_102_249_L2.json (
  echo === 102_249
  "%PY%" -u "%A5%\scripts\fem2inp.py" "%D%\102_249.fem" "%W%"
  call abaqus job=dj_102_249_L1 input=dj_102_249_L1.inp cpus=12 interactive ask_delete=OFF
  call abaqus python "%A5%\scripts\odb_peak.py" dj_102_249_L1.odb peak_102_249_L1.json
  if exist peak_102_249_L1.json del /q dj_102_249_L1.odb dj_102_249_L1.inp dj_102_249_L0.inp
  call abaqus python "%A5%\scripts\hot_nodes.py" "%G%\dj_102_249_L0.odb" hot_102_249.json 0.70
  "%PY%" -u "%A5%\scripts\fem2inp_l2.py" "%D%\102_249.fem" "%W%" hot_102_249.json
  call abaqus job=dj_102_249_L2 input=dj_102_249_L2.inp cpus=12 interactive ask_delete=OFF
  call abaqus python "%A5%\scripts\odb_peak2.py" dj_102_249_L2.odb peak_102_249_L2.json l2_102_249.json
  if exist peak_102_249_L2.json del /q dj_102_249_L2.odb dj_102_249_L2.inp
  echo === done 102_249
)
echo ALLDONE
