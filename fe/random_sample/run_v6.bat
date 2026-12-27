@echo off
set PYTHONHOME=
set PYTHONPATH=
set PY=python
set A5=C:\work\surrogate-fe
title article_5 v6 refinement study
start "article_5 deck download" /min cmd /c ""%PY%" -u "%A5%\scripts\v6\get_decks.py" > "%A5%\notes\v6_decks_log.txt" 2>&1"
echo Running the article_5 refinement study. Progress: notes\v6_log.txt. Keep this window open.
"%PY%" -u "%A5%\scripts\v6\run_v6.py" > "%A5%\notes\v6_log.txt" 2>&1
