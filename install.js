module.exports = {
  "run": [
    // Step 1: Remove existing app directory
    {
      "method": "shell.run",
      "params": {
        "message": "{{platform === 'win32' ? 'rmdir /s /q app || echo App directory not found' : 'rm -rf app || echo App directory not found'}}"
      }
    },
    // Step 2: Clone repository
    {
      "method": "shell.run",
      "params": {
        "message": "git clone -b main https://github.com/TheAwaken1/StemXtract.git app"
      }
    },
    // Step 3: Create the venv with a supported Python version. yt-dlp 2026.10.26+
    // requires Python 3.11, so relying on Pinokio's older default can leave the
    // downloader permanently stuck on an obsolete release.
    {
      "method": "shell.run",
      "params": {
        "venv": "env",
        "venv_python": "3.11",
        "path": "app",
        "message": "python --version"
      }
    },
    // Step 4: Install PyTorch and related packages
    {
      "method": "script.start",
      "params": {
        "uri": "torch.js",
        "params": {
          "venv": "env",                // Edit this to customize the venv folder path
          "path": "app",                // Edit this to customize the path to start the shell from
          // xformers: true   // uncomment this line if your project requires xformers
          // triton: true   // uncomment this line if your project requires triton
          "sageattention2": true   // uncomment this line if your project requires sageattention
        }
      }
    },
    // Step 5: Install core Python dependencies
    {
      "method": "shell.run",
      "params": {
        "venv": "env",                // Edit this to customize the venv folder path
        "path": "app",                // Edit this to customize the path to start the shell from
        "message": [
          "uv pip install demucs==4.0.1",
          "uv pip install gradio==5.27.0",
          "uv pip install resampy==0.4.3" 
        ]
      }
    },
    // Step 6: Install additional Python dependencies
    {
      "method": "shell.run",
      "params": {
        "venv": "env",                // Edit this to customize the venv folder path
        "path": "app",                // Edit this to customize the path to start the shell from
        "bluefairy": "off",          // Repair/install must be able to fetch current yt-dlp
        "message": [
          "uv pip install gradio devicetorch",
          "uv pip install -r requirements.txt",
          // yt-dlp is unpinned in requirements.txt; force the latest release so
          // fresh installs aren't left on a stale resolver-cached version that
          // YouTube's bot detection may already reject with HTTP 403.
          "uv pip install yt-dlp -U"
        ]
      }
    },
    // Step 7: Install Linux system libraries and build tools. Pinokio provides FFmpeg on PATH.
    {
      "when": "{{platform === 'linux'}}",
      "method": "shell.run",
      "params": {
        "message": [
          "sudo apt-get update && sudo apt-get install -y libsndfile1-dev cmake gfortran || sudo yum install -y libsndfile-devel cmake gcc-gfortran || echo 'Install libsndfile, cmake, and gfortran using your package manager.'"
        ]
      }
    },
    // Step 8: Notify user
    {
      "method": "notify",
      "params": {
        "html": "Installation complete. Click the 'start' tab to launch StemXtract!"
      }
    }
  ]
};
