module.exports = {
  requires: { bundle: "ai" },
  run: [
    {
      when: "{{!exists('app')}}",
      method: "shell.run",
      params: { message: "git clone -b main https://github.com/TheAwaken1/StemXtract.git app" }
    },
    // Linux libraries must be available before the import check.
    {
      "when": "{{platform === 'linux'}}",
      "method": "shell.run",
      "params": {
        "message": [
          "sudo apt-get update && sudo apt-get install -y libsndfile1-dev cmake gfortran || sudo yum install -y libsndfile-devel cmake gcc-gfortran || echo 'Install libsndfile, cmake, and gfortran using your package manager.'"
        ]
      }
    },
    ...require("./setup").steps(),
    {
      "method": "notify",
      "params": {
        "html": "Installation complete. Click the 'start' tab to launch StemXtract!"
      }
    }
  ]
};
