@echo off
echo ============================================================
echo  Parallel Computing Project — BiLSTM + Chrion HC
echo ============================================================

call venv\Scripts\activate.bat

if "%1"=="phase1" (
    echo Running Phase 1...
    python phase1_train.py
) else if "%1"=="phase2" (
    echo Running Phase 2...
    python phase2_chrion.py
) else if "%1"=="all" (
    echo Running Phase 1 then Phase 2...
    python phase1_train.py
    python phase2_chrion.py
) else (
    echo Usage:
    echo   run.bat phase1   ^← Train BiLSTM + measure baseline
    echo   run.bat phase2   ^← Chrion HC workflow
    echo   run.bat all      ^← Both phases in sequence
)
