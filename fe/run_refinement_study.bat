@echo off
set PYTHONHOME=
set PYTHONPATH=
set PY=python
if "%A5_ROOT%"=="" (set A5=%CD%) else (set A5=%A5_ROOT%)
set D=%A5%\data\deepjeb\decks\SolverDeck
set W=%A5%\fe_runs\deepjeb_gci
cd /d %W%
echo START %DATE% %TIME%
for %%N in (10_30 101_428 101_479 101_56 101_78 101_86 102_240 102_249 102_38 102_79 107_113 107_147) do (
  if not exist %W%\peak_%%N_L1.json (
    echo === %%N %TIME%
    "%PY%" -u "%A5%\fe\fem2inp.py" "%D%\%%N.fem" "%W%"
    call C:\SIMULIA\Commands\abaqus.bat job=dj_%%N_L0 input=dj_%%N_L0.inp cpus=12 interactive ask_delete=OFF
    call C:\SIMULIA\Commands\abaqus.bat python "%A5%\fe\odb_peak.py" dj_%%N_L0.odb peak_%%N_L0.json
    call C:\SIMULIA\Commands\abaqus.bat job=dj_%%N_L1 input=dj_%%N_L1.inp cpus=12 interactive ask_delete=OFF
    call C:\SIMULIA\Commands\abaqus.bat python "%A5%\fe\odb_peak.py" dj_%%N_L1.odb peak_%%N_L1.json
    del /q dj_%%N_L1.odb dj_%%N_L1.inp
    echo === done %%N %TIME%
  )
)
echo DONE %DATE% %TIME%
