const test = require("node:test")
const assert = require("node:assert/strict")
const fs = require("node:fs")
const os = require("node:os")
const path = require("node:path")
const { steps, switchEnvironment } = require("../setup")

function fixture(t, version) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "stemxtract-"))
  t.after(() => fs.rmSync(root, { recursive: true, force: true }))
  const app = path.join(root, "app")
  fs.mkdirSync(app)
  if (version) {
    fs.mkdirSync(path.join(app, "env"))
    fs.writeFileSync(path.join(app, "env", "pyvenv.cfg"), version)
  }
  return { root, app }
}

test("fresh setup and first launch on legacy Python stage the same environment", t => {
  const fresh = fixture(t)
  const legacy = fixture(t, "version = 3.10.20\r\n")
  const plan = steps(fresh)
  assert.deepEqual(steps({ ...legacy, launchOnly: true }), plan)
  assert.match(plan[0].params.message, /uv venv --python 3\.11 --relocatable/)
  assert.equal(plan[1].params.uri, "torch.js")
  assert.equal(plan[1].params.params.venv, ".stemxtract-next")
  assert.equal(plan[2].params.venv, ".stemxtract-next")
  assert.equal(plan[3].params.message, "node setup.js activate")
})

test("supported environments refresh yt-dlp on Update and skip setup on Start", t => {
  for (const version of ["version_info = 3.11.11", "version = 3.12.1"]) {
    const env = fixture(t, version)
    assert.deepEqual(steps({ ...env, launchOnly: true }), [])
    const plan = steps(env)
    assert.equal(plan.length, 1)
    assert.equal(plan[0].params.venv, "env")
    assert.match(plan[0].params.message, /--upgrade-package yt-dlp /)
  }
})

test("activation preserves exports and backs up only existing environments", t => {
  for (const version of [undefined, "version = 3.10.20"]) {
    const { root, app } = fixture(t, version)
    const next = path.join(app, ".stemxtract-next")
    fs.mkdirSync(next)
    fs.writeFileSync(path.join(next, "pyvenv.cfg"), "version_info = 3.11.11")
    fs.writeFileSync(path.join(app, "output"), "saved")
    switchEnvironment(root)
    assert.equal(fs.readFileSync(path.join(app, "output"), "utf8"), "saved")
    assert.deepEqual(steps({ app, launchOnly: true }), [])
    const backups = path.join(root, ".stemxtract-backups")
    assert.equal(fs.existsSync(backups), Boolean(version))
    if (version) {
      const [backup] = fs.readdirSync(backups)
      assert.equal(fs.readFileSync(path.join(backups, backup, "pyvenv.cfg"), "utf8"), version)
    }
  }
})

test("failed promotion restores the working environment", t => {
  const version = "version = 3.10.20"
  const { root, app } = fixture(t, version)
  assert.throws(() => switchEnvironment(root), { code: "ENOENT" })
  assert.equal(fs.readFileSync(path.join(app, "env", "pyvenv.cfg"), "utf8"), version)
})
