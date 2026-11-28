() => {
    let editor;

    function peaks(buffer) {
        const channels = Array.from({ length: buffer.numberOfChannels }, (_, i) => buffer.getChannelData(i));
        const count = Math.min(1400, buffer.length);
        const result = new Float32Array(count);
        for (let bar = 0; bar < count; bar++) {
            const from = Math.floor(bar * buffer.length / count);
            const to = Math.floor((bar + 1) * buffer.length / count);
            const stride = Math.max(1, Math.floor((to - from) / 32));
            for (let sample = from; sample < to; sample += stride) {
                for (const channel of channels) result[bar] = Math.max(result[bar], Math.abs(channel[sample]));
            }
        }
        return result;
    }

    async function loadAudio(context, file) {
        const response = await fetch(file.url);
        if (!response.ok) throw new Error("Couldn't load the audio for editing.");
        return context.decodeAudioData(await response.arrayBuffer());
    }

    function attach(root) {
        const field = name => root.querySelector(`[data-field="${name}"]`);
        const action = name => root.querySelector(`[data-action="${name}"]`);
        const status = root.querySelector(".vocal-feedback");
        const preview = root.querySelector("[data-adjusted-result]");
        const previewPlayer = preview.querySelector("audio");
        const previewStale = preview.querySelector("[data-preview-stale]");
        const automaticPlayer = document.getElementById("automatic-blend");
        const lanes = [...root.querySelectorAll("canvas")];
        const state = { token: 0, request: 0, playing: null };
        let context;
        let automaticButton, idleLabel;

        function setStatus(text) {
            status.textContent = text;
        }

        function setControls(ready, updating = false) {
            root.querySelectorAll("button, input, select").forEach(control => {
                control.disabled = !ready;
            });
            action("apply").disabled = !ready || updating;
            action("run").disabled = !ready || updating;
            action("download").disabled = !ready || updating;
        }

        function resetControls() {
            for (const [name, value] of Object.entries({ shift: 0, level: 100, backingLevel: 100, key: 0, loopStart: 0, loopLength: 4 })) {
                field(name).value = value;
            }
            field("format").selectedIndex = [...field("format").options].findIndex(option => option.defaultSelected);
        }

        function stop() {
            if (state.playing) {
                state.playing.source.stop();
                state.playing.source.disconnect();
            }
            state.playing = null;
            action("play").textContent = "Play loop";
        }

        function playingAutomaticButton() {
            const button = automaticPlayer?.querySelector(".play-pause-button");
            if (button !== automaticButton) {
                automaticButton = button;
                idleLabel = button?.getAttribute("aria-label");
            }
            return button && button.getAttribute("aria-label") !== idleLabel ? button : null;
        }

        function pauseAutomatic() {
            playingAutomaticButton()?.click();
        }

        function close() {
            stop();
            preview.hidden = true;
            if (previewPlayer.hasAttribute("src")) {
                previewPlayer.removeAttribute("src");
                previewPlayer.load();
            }
            state.previewSettings = state.pendingPreview = null;
            state.token++;
            state.session = null;
            state.backing = state.vocal = null;
            state.appliedKey = 0;
            if (context) context.close().catch(() => {});
            context = null;
            setControls(false);
        }

        async function open(backing, vocal, data) {
            close();
            const token = state.token;
            resetControls();
            setStatus("Loading waveforms…");
            try {
                const settings = JSON.parse(data);
                const Context = window.AudioContext || window.webkitAudioContext;
                context = new Context({ sampleRate: settings.sampleRate });
                const [music, voice] = await Promise.all([loadAudio(context, backing), loadAudio(context, vocal)]);
                if (token !== state.token) return;
                state.session = settings.session;
                state.backing = { buffer: music, scale: settings.backingScale, peaks: peaks(music) };
                state.vocal = { buffer: voice, scale: settings.vocalScale, peaks: peaks(voice) };
                state.offset = settings.offset;
                state.duration = Math.max(music.duration, voice.duration, settings.offset + voice.duration);
                field("loopStart").max = state.duration;
                setControls(true);
                setStatus("");
                draw();
            } catch (error) {
                if (token === state.token) setStatus(error.message);
            }
        }

        const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
        const shift = () => clamp(field("shift").valueAsNumber || 0, -state.duration * 1000, state.duration * 1000) / 1000;
        const latestStart = () => Math.max(0, state.duration - 0.1);
        const start = () => clamp(field("loopStart").valueAsNumber || 0, 0, latestStart());
        const loopSeconds = () => Math.min(Number(field("loopLength").value), state.duration - start());
        const vocalOffset = () => state.offset + shift();
        const gain = name => Number(field(name).value) / 100;
        const mixSettings = () => ({
            key: field("key").valueAsNumber,
            shift: shift(),
            level: gain("level"),
            backing_level: gain("backingLevel"),
        });

        function updatePreviewStatus() {
            previewStale.hidden = !state.previewSettings ||
                state.previewSettings === JSON.stringify(mixSettings());
        }

        function draw() {
            if (!state.session || !root.offsetWidth) return;
            for (const canvas of lanes) {
                const bounds = canvas.getBoundingClientRect();
                const ratio = window.devicePixelRatio || 1;
                canvas.width = Math.round(bounds.width * ratio);
                canvas.height = Math.round(bounds.height * ratio);
                const ctx = canvas.getContext("2d");
                const { width, height } = canvas;
                const scale = width / state.duration;
                const isVocal = canvas.dataset.wave === "vocal";
                const track = isVocal ? state.vocal : state.backing;
                const x0 = isVocal ? vocalOffset() * scale : 0;
                ctx.fillStyle = "#ffffff0c";
                ctx.fillRect(0, height / 2, width, ratio);
                ctx.fillStyle = "#ff714622";
                ctx.fillRect(start() * scale, 0, loopSeconds() * scale, height);
                ctx.fillStyle = isVocal ? "#ff855d" : "#b7e0c1";
                const dx = track.buffer.duration * scale / track.peaks.length;
                for (let i = 0; i < track.peaks.length; i++) {
                    const bar = Math.max(ratio, track.peaks[i] * height * .9);
                    ctx.fillRect(x0 + dx * i, (height - bar) / 2, Math.max(dx, ratio), bar);
                }
                ctx.fillStyle = "#fff3df";
                ctx.fillRect(start() * scale, 0, ratio, height);
            }
            for (const name of ["level", "backingLevel"]) {
                root.querySelector(`[data-display="${name}"]`).value = `${field(name).value}%`;
            }
        }

        function mixRegion(first, length) {
            const rate = context.sampleRate;
            const backing = state.backing.buffer;
            const vocal = state.vocal.buffer;
            const channels = Math.max(backing.numberOfChannels, vocal.numberOfChannels);
            const offset = Math.round(vocalOffset() * rate);
            const backingGain = state.backing.scale * gain("backingLevel");
            const vocalGain = state.vocal.scale * gain("level");
            const mix = Array.from({ length: channels }, () => new Float32Array(length));
            let peak = 1;
            for (let channel = 0; channel < channels; channel++) {
                const music = backing.getChannelData(Math.min(channel, backing.numberOfChannels - 1));
                const voice = vocal.getChannelData(Math.min(channel, vocal.numberOfChannels - 1));
                const output = mix[channel];
                for (let i = 0; i < length; i++) {
                    const position = first + i;
                    const sample = (music[position] || 0) * backingGain + (voice[position - offset] || 0) * vocalGain;
                    output[i] = sample;
                    peak = Math.max(peak, Math.abs(sample));
                }
            }
            return { mix, peak };
        }

        function playLoop() {
            previewPlayer.pause();
            pauseAutomatic();
            const rate = context.sampleRate;
            const length = Math.max(1, Math.round(loopSeconds() * rate));
            const { mix, peak } = mixRegion(Math.round(start() * rate), length);
            const buffer = context.createBuffer(mix.length, length, rate);
            for (let channel = 0; channel < mix.length; channel++) {
                if (peak > 1) for (let i = 0; i < length; i++) mix[channel][i] /= peak;
                buffer.copyToChannel(mix[channel], channel);
            }
            const now = context.currentTime;
            const phase = state.playing ? (now - state.playing.started + state.playing.phase) % buffer.duration : 0;
            stop();
            const source = context.createBufferSource();
            source.buffer = buffer;
            source.loop = true;
            source.connect(context.destination);
            source.start(now, phase);
            state.playing = { source, started: now, phase };
            action("play").textContent = "Pause loop";
        }

        function refresh() {
            draw();
            updatePreviewStatus();
            if (state.playing) playLoop();
        }

        function moveTo(ms) {
            field("shift").value = Math.round(clamp(ms, -state.duration * 1000, state.duration * 1000));
            refresh();
        }

        function apply() {
            const key = field("key").valueAsNumber;
            if (!Number.isFinite(key) || key < -12 || key > 12) {
                setStatus("Choose a vocal key change between −12 and +12 semitones.");
                return;
            }
            submitRequest("vocal-edit", { key }, "Updating vocal key…");
        }

        function submitRequest(id, payload, message) {
            const bridge = document.querySelector(`#${id}-request textarea, #${id}-request input`);
            const submit = document.querySelector(`#${id}-submit`);
            if (!bridge || !submit) {
                setStatus("The vocal controls are unavailable. Try blending again.");
                return;
            }
            setStatus(message);
            setControls(true, true);
            bridge.value = JSON.stringify({ session: state.session, request: ++state.request, ...payload });
            bridge.dispatchEvent(new Event("input", { bubbles: true }));
            requestAnimationFrame(() => submit.click());
        }

        async function transformed(file, data) {
            if (!state.session || !data) return;
            const result = JSON.parse(data);
            if (result.session !== state.session || result.request !== state.request) return;
            const token = state.token;
            try {
                if (result.error) throw new Error(result.error);
                const buffer = await loadAudio(context, file);
                if (token !== state.token) return;
                state.vocal = { buffer, scale: result.scale, peaks: peaks(buffer) };
                state.appliedKey = result.key;
                setStatus("Vocal key applied.");
                refresh();
            } catch (error) {
                if (token === state.token) setStatus(error.message);
            } finally {
                if (token === state.token) setControls(true);
            }
        }

        function requestMix(action) {
            const settings = mixSettings();
            if (settings.key !== state.appliedKey) {
                setStatus("Apply the vocal key change first.");
                return;
            }
            const format = field("format").value;
            if (action === "preview") state.pendingPreview = JSON.stringify(settings);
            submitRequest("vocal-export", { ...settings, action, format },
                          action === "preview" ? "Running adjusted mix…" : `Preparing your ${format}…`);
        }

        function exported(file, data, downloadFile) {
            if (!state.session || !data) return;
            const result = JSON.parse(data);
            if (result.session !== state.session || result.request !== state.request) return;
            if (file?.url && result.action === "preview") {
                previewPlayer.src = file.url;
                state.previewSettings = state.pendingPreview;
                preview.hidden = false;
                updatePreviewStatus();
                setStatus("Adjusted mix ready to play.");
                preview.scrollIntoView({ block: "nearest" });
            } else {
                if (file) downloadFile(file);
                setStatus(result.error || "Adjusted mix ready.");
            }
            state.pendingPreview = null;
            setControls(true);
        }

        root.addEventListener("click", async event => {
            if (!state.session) return;
            const button = event.target.closest("button");
            if (!button) return;
            switch (button.dataset.action) {
                case "play":
                    if (state.playing) stop();
                    else {
                        try { await context.resume(); if (state.session) playLoop(); }
                        catch (error) { setStatus(error.message); }
                    }
                    break;
                case "earlier": moveTo(shift() * 1000 - 25); break;
                case "later": moveTo(shift() * 1000 + 25); break;
                case "apply": apply(); break;
                case "run": requestMix("preview"); break;
                case "download": requestMix("download"); break;
            }
        });
        root.addEventListener("input", event => {
            if (!state.session) return;
            if (event.target.dataset.field === "key") updatePreviewStatus();
            else if (event.target.dataset.field !== "format") refresh();
        });
        previewPlayer.addEventListener("play", () => {
            stop();
            pauseAutomatic();
        });
        if (automaticPlayer) {
            playingAutomaticButton();
            let wasPlaying = false;
            const observer = new MutationObserver(() => {
                const playing = Boolean(playingAutomaticButton());
                if (playing && !wasPlaying) {
                    stop();
                    previewPlayer.pause();
                }
                wasPlaying = playing;
            });
            observer.observe(automaticPlayer, { childList: true, subtree: true, attributes: true,
                                                attributeFilter: ["aria-label"] });
        }

        for (const canvas of lanes) {
            const isVocal = canvas.dataset.wave === "vocal";
            const seconds = event => {
                const bounds = canvas.getBoundingClientRect();
                return clamp((event.clientX - bounds.left) / bounds.width, 0, 1) * state.duration;
            };
            let drag = null;
            canvas.addEventListener("pointerdown", event => {
                if (!state.session || event.button !== 0) return;
                canvas.setPointerCapture(event.pointerId);
                drag = { x: event.clientX, seconds: seconds(event), shift: shift(), moved: false };
            });
            canvas.addEventListener("pointermove", event => {
                if (!drag || !isVocal || !state.session) return;
                if (drag.moved || Math.abs(event.clientX - drag.x) >= 4) {
                    drag.moved = true;
                    moveTo((drag.shift + seconds(event) - drag.seconds) * 1000);
                }
            });
            canvas.addEventListener("pointercancel", () => { drag = null; });
            canvas.addEventListener("pointerup", event => {
                if (!drag || !state.session) return;
                if (!drag.moved) {
                    field("loopStart").value = Math.min(seconds(event), latestStart()).toFixed(2);
                    refresh();
                }
                drag = null;
            });
        }
        const observer = new ResizeObserver(() => {
            if (root.offsetWidth) draw();
            else {
                stop();
                previewPlayer.pause();
            }
        });
        observer.observe(root);
        setControls(false);
        return { root, open, close, transformed, exported };
    }

    window.stemXtractVocalEditor = {
        open(backing, vocal, data) {
            const root = document.querySelector("#vocal-editor .vocal-editor");
            if (root && backing && vocal && data) {
                if (editor?.root !== root) editor = attach(root);
                editor.open(backing, vocal, data);
            }
        },
        close: () => editor?.close(),
        transformed: (file, data) => editor?.transformed(file, data),
        exported: (file, data, downloadFile) => editor?.exported(file, data, downloadFile),
    };
}
