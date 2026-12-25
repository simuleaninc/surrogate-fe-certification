@echo off
set PYTHONHOME=
set PYTHONPATH=
rem set A5 to the project folder (with data, fe_runs and scripts) and PY to python
if not defined PY set PY=python
if not defined A5 set A5=%CD%
set D=%A5%\data\deepjeb\decks\SolverDeck
set G=%A5%\fe_runs\deepjeb_gci
set W=%A5%\fe_runs\deepjeb_l2_f07
cd /d %W%
echo START
for %%N in (10_30 101_479 101_56 101_428 102_38 102_79 107_147 102_240 101_78 107_113 101_86) do (
  if not exist %W%\peak_%%N_L2.json (
    echo === %%N
    call abaqus python "%A5%\scripts\hot_nodes.py" "%G%\dj_%%N_L0.odb" hot_%%N.json 0.70
    "%PY%" -u "%A5%\scripts\fem2inp_l2.py" "%D%\%%N.fem" "%W%" hot_%%N.json
    call abaqus job=dj_%%N_L2 input=dj_%%N_L2.inp cpus=12 interactive ask_delete=OFF
    call abaqus python "%A5%\scripts\odb_peak2.py" dj_%%N_L2.odb peak_%%N_L2.json l2_%%N.json
    if exist peak_%%N_L2.json if not "%%N"=="10_30" if not "%%N"=="101_56" del /q dj_%%N_L2.odb dj_%%N_L2.inp
    echo === done %%N
  )
)
echo DONE
call "%A5%\scripts\run_h4_102_249.bat"
