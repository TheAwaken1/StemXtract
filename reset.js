module.exports = {
  run: [
    {
      when: "{{exists('app/env')}}",
      method: "fs.rm",
      params: { path: "app/env" }
    },
    {
      when: "{{exists('app/.stemxtract-next')}}",
      method: "fs.rm",
      params: { path: "app/.stemxtract-next" }
    },
    {
      method: "script.start",
      params: { uri: "install.js" }
    }
  ]
};
