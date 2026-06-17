@echo off
echo ============================================================
echo  SETUP - Parallel Computing Project
echo  D:\Parallel Computing
echo ============================================================

:: Tạo thư mục
mkdir models 2>nul
mkdir results 2>nul
echo [OK] Created folders: models/, results/

:: Kiểm tra Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found! Install Python 3.9+ from python.org
    pause
    exit /b 1
)
python --version
echo [OK] Python found

:: Kiểm tra GPU
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [WARN] nvidia-smi not found. Check NVIDIA driver.
) else (
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    echo [OK] GPU found
)

:: Tạo virtual environment
echo.
echo [STEP 1] Creating virtual environment...
python -m venv venv
call venv\Scripts\activate.bat
echo [OK] venv activated

:: Upgrade pip
echo.
echo [STEP 2] Upgrading pip...
python -m pip install --upgrade pip -q

:: Cài PyTorch cho RTX 5060 (Blackwell CUDA 12.8)
echo.
echo [STEP 3] Installing PyTorch (CUDA 12.8 for RTX 5060)...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 -q
if errorlevel 1 (
    echo [WARN] cu128 failed, trying nightly...
    pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128 -q
)
echo [OK] PyTorch installed

:: Cài các thư viện khác
echo.
echo [STEP 4] Installing other dependencies...
pip install -r requirements.txt -q
echo [OK] Dependencies installed

:: Kiểm tra CUDA
echo.
echo [STEP 5] Verifying CUDA...
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

:: Download GloVe
echo.
echo [STEP 6] Downloading GloVe embeddings (~330MB)...
if exist "models\glove.6B.100d.txt" (
    echo [SKIP] GloVe already exists
) else (
    echo Downloading from nlp.stanford.edu...
    powershell -Command "Invoke-WebRequest -Uri 'https://nlp.stanford.edu/data/glove.6B.zip' -OutFile 'models\glove.6B.zip' -UseBasicParsing"
    powershell -Command "Expand-Archive -Path 'models\glove.6B.zip' -DestinationPath 'models' -Force"
    del models\glove.6B.zip
    del models\glove.6B.50d.txt 2>nul
    del models\glove.6B.200d.txt 2>nul
    del models\glove.6B.300d.txt 2>nul
    echo [OK] GloVe downloaded to models/glove.6B.100d.txt
)

echo.
echo ============================================================
echo  SETUP COMPLETE!
echo ============================================================
echo.
echo  Next steps:
echo    1. Activate venv:   venv\Scripts\activate
echo    2. Train Phase 1:   python phase1_train.py
echo    3. Run Phase 2:     python phase2_chrion.py
echo.
pause
