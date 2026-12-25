@echo off
rem stress at the h/4 peak location on the dataset and h/2 meshes; h/2 models are solved again and kept
rem set A5 to the project folder (with data, fe_runs and scripts) and PY to python
if not defined PY set PY=python
if not defined A5 set A5=%CD%
set D=%A5%\data\deepjeb\decks\SolverDeck
set G=%A5%\fe_runs\deepjeb_gci
set P=%A5%\fe_runs\deepjeb_l2_f07
set W=%A5%\fe_runs\deepjeb_l1_loc
if not exist %W% mkdir %W%
cd /d %W%
echo START %TIME%
cd /d %W%
for %%N in (10_30 101_479 101_56 102_249 102_38 101_428 102_240 101_78 107_147 101_86 102_79 107_113) do if not exist at_%%N_L0.json call abaqus python "%A5%\scripts\at_peak.py" "%G%\dj_%%N_L0.odb" "%P%\peak_%%N_L2.json" at_%%N_L0.json
if not exist at_10_30_L1.json call abaqus python "%A5%\scripts\at_peak.py" "%A5%\fe_runs\figs\dj_10_30_L1.odb" "%P%\peak_10_30_L2.json" at_10_30_L1.json
if not exist at_10_30_L2.json call abaqus python "%A5%\scripts\at_peak.py" "%P%\dj_10_30_L2.odb" "%P%\peak_10_30_L2.json" at_10_30_L2.json
for %%N in (101_479 101_56 102_249 102_38 101_428 102_240 101_78 107_147 101_86 102_79 107_113) do (
  if not exist at_%%N_L1.json (
    echo === %%N
    "%PY%" -u "%A5%\scripts\fem2inp.py" "%D%\%%N.fem" "%W%"
    del /q dj_%%N_L0.inp
    call abaqus job=dj_%%N_L1 input=dj_%%N_L1.inp cpus=12 interactive ask_delete=OFF
    call abaqus python "%A5%\scripts\at_peak.py" dj_%%N_L1.odb "%P%\peak_%%N_L2.json" at_%%N_L1.json
    if exist at_%%N_L1.json del /q dj_%%N_L1.inp
    echo === done %%N
  )
)
echo ALLDONE %TIME%
