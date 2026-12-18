const fs = require("node:fs")
const path = require("node:path")

const staging = ".stemxtract-next"

function supported(app) {
  const config = path.join(app, "env", "pyvenv.cfg")
  if (!fs.existsSync(config)) return false
  // Both stdlib venv and uv write the interpreter version, under different keys.
  const version = fs.readFileSync(config, "utf8").match(/^version(?:_info)?\s*=\s*(\d+)\.(\d+)/m)
  return version && Number(version[1]) === 3 && Number(version[2]) >= 11
}

function steps({ launchOnly = false, app = path.join(__dirname, "app") } = {}) {
  const rebuild = !supported(app)
  if (!rebuild && launchOnly) return []
  const venv = rebuild ? staging : "env"
  const run = []
  if (rebuild) {
    run.push({
      when: "{{!exists('app/.stemxtract-next/pyvenv.cfg')}}",
      method: "shell.run",
      params: {
        path: "app",
        bluefairy: "off",
        message: `uv venv --python 3.11 --relocatable ${staging}`
      }
    }, {
      method: "script.start",
      params: { uri: "torch.js", params: { path: "app", venv } }
    })
  }
  // Use the tested Gradio stack for new environments. Leave working installs alone.
  const dependencies = [
    "uv pip install -r requirements.txt demucs==4.0.1 resampy==0.4.3 devicetorch",
    "--upgrade-package yt-dlp --upgrade-package yt-dlp-ejs"
  ]
  if (rebuild) dependencies.push("fastapi==0.128.0 huggingface-hub==1.3.7 numba==0.63.1 setuptools==80.9.0")
  run.push({
    method: "shell.run",
    params: {
      path: "app",
      venv,
      bluefairy: "off",
      message: dependencies.join(" ")
    }
  })
  if (rebuild) {
    // Run outside the venv so Windows can rename it after Python exits.
    run.push({ method: "shell.run", params: { message: "node setup.js activate" } })
  }
  return run
}

function verify(app, venv) {
  const python = path.join(app, venv, process.platform === "win32" ? "Scripts/python.exe" : "bin/python")
  require("node:child_process").execFileSync(python, ["-c", [
    "import sys, importlib.metadata as meta",
    "from packaging.version import Version",
    "assert sys.version_info[:2] == (3, 11)",
    "assert Version(meta.version('yt-dlp')) >= Version('2026.12.12')",
    "assert meta.version('gradio') == '5.27.0'",
    "import stemxtract, yt_dlp_ejs, pedalboard",
    "stemxtract.create_interface()"
  ].join("\n")], {
    cwd: app, stdio: "inherit", env: { ...process.env, GRADIO_ANALYTICS_ENABLED: "False" }
  })
}

function switchEnvironment(root) {
  const current = path.join(root, "app", "env")
  const next = path.join(root, "app", staging)
  const backup = path.join(root, ".stemxtract-backups", `env-${Date.now()}`)
  const existing = fs.existsSync(current)
  if (existing) {
    fs.mkdirSync(path.dirname(backup), { recursive: true })
    fs.renameSync(current, backup)
  }
  try {
    fs.renameSync(next, current)
  } catch (error) {
    if (existing) fs.renameSync(backup, current)
    throw error
  }
  if (existing) console.log("Previous Python environment saved in", backup)
}

module.exports = { steps, verify, switchEnvironment }
if (require.main === module && process.argv[2] === "activate") {
  verify(path.join(__dirname, "app"), staging)
  switchEnvironment(__dirname)
}
