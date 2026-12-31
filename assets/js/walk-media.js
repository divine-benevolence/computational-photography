/* walk-media.js: sound, generated pictures, cameras. Loaded by walk.js; the same file in every guide that uses it. */
(function () {
'use strict';
const WALK = typeof module !== 'undefined' && module.exports ? require('./walk.js') : window.WALK;
const { map, zip, flat, sum, mean, max, amax, mse, T, dot, mul, range, clip, rne, n, sg, list, norm, softmax, inv } = WALK.h, add = WALK.add;
const N0 = x => n(x, 0), N1 = x => n(x, 1), N2 = x => n(x, 2), N3 = x => n(x, 3), N4 = x => n(x, 4);

add('mel', {
  t: 'From sound to a mel spectrogram: one frame',
  task: 'Speech models do not hear the wave itself. A short piece of it is cut out, faded at the edges and split into frequencies. The frequencies are then grouped the way the ear does it, and the logarithm makes quiet sounds visible.',
  ctl: [{ k: 'f', label: 'Tone in the sound', v: 2, data: 1, o: [[1, '1 kHz'], [2, '2 kHz'], [3, '3 kHz']] }],
  given: c => ({ x: [range(8).map(i => Math.round(1000 * (0.8 * Math.sin(2 * Math.PI * c.f * i / 8) + 0.2 * Math.sin(2 * Math.PI * i / 8 + 1))) / 1000), 'Eight samples of a sound recorded at 8 kHz (a millisecond). Real frames have 400 samples at 16 kHz.', { c: range(8).map(i => 't ' + i) }] }),
  run({ x }, c, s) {
    const w = range(8).map(i => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / 8)), y = x.map((v, i) => v * w[i]), K = range(5), re = K.map(k => sum(y.map((v, i) => v * Math.cos(2 * Math.PI * k * i / 8)))), im = K.map(k => -sum(y.map((v, i) => v * Math.sin(2 * Math.PI * k * i / 8)))), P = re.map((v, k) => v * v + im[k] ** 2), F = [[1, 1, 0, 0, 0], [0, 0.5, 1, 0, 0], [0, 0, 0.3, 1, 0.7]], M = F.map(r => dot(r, P)), kc = { c: K.map(k => k + ' kHz') };
    s('Fade the edges', 'w_i = ½ − ½ cos(@{2πi}{N}),   y = w · x', ['x'], { w: [w, 'Hann window'], y: [y, 'faded frame'] }, 'Without it, the hard cut would look like sound at every frequency.', { y: (i, j) => `${N3(w[j])} · ${N3(x[j])} = ${N3(y[j])}` });
    s('Split into frequencies', 'R_k = Σ_i y_i cos(@{2πki}{N}),   I_k = −Σ_i y_i sin(@{2πki}{N})', ['y'], { R: [re, 'how much the frame agrees with a cosine of each frequency', kc], I: [im, 'the same for a sine', kc] }, 'The fast Fourier transform gets the same numbers with far fewer steps.');
    s('Take the power', 'P = R^2 + I^2', ['R', 'I'], { P: [P, 'strength of each frequency; the phase is thrown away', kc] }, '', (i, j) => `${N3(re[j])}^2 + ${N3(im[j])}^2 = ${N3(P[j])}`);
    s('Group like the ear', 'F = mel filter bank,   M = F P', ['P'], { F: [F, 'three overlapping filters, narrow for low tones and wide for high ones', { d: 1, r: ['low', 'middle', 'high'], ...kc }], M: [M, 'energy in each band', { c: ['low', 'middle', 'high'] }] }, 'Whisper uses 80 or 128 bands.');
    s('Logarithm', 'm = log_{10}(M + ε)', ['M'], { m: [M.map(v => Math.log10(v + 1e-6)), 'one column of the spectrogram', { c: ['low', 'middle', 'high'] }] }, 'The frame moves on by 10 ms, and the next column is computed the same way.');
  }
});

add('ctc', {
  t: 'CTC: read a word out of too many frames',
  task: 'A speech model gives a letter, or a blank, for every short frame, so the same letter appears several times. CTC says: first join repeats, then remove blanks. For training, all ways to spell the word are added up.',
  given: () => ({ P: [[[0.1, 0.8, 0.1], [0.2, 0.7, 0.1], [0.6, 0.2, 0.2], [0.2, 0.1, 0.7], [0.3, 0.1, 0.6]], 'Probability of each symbol in five frames; – is the blank.', { d: 1, r: range(5).map(i => 'frame ' + (i + 1)), c: ['–', 'a', 'b'] }] }),
  run({ P }, c, s) {
    const S = ['–', 'a', 'b'], b = P.map(r => r.indexOf(Math.max(...r))), jn = b.filter((v, i) => !i || v !== b[i - 1]), L = [0, 1, 0, 2, 0], rl = { r: ['–', 'a', '–', 'b', '–'], c: range(5).map(i => 'fr ' + (i + 1)) }, A = L.map(() => Array(5).fill(0)); A[0][0] = P[0][0]; A[1][0] = P[0][1];
    for (let t = 1; t < 5; t++) for (let i = 0; i < 5; i++) { let v = A[i][t - 1] + (i ? A[i - 1][t - 1] : 0); if (i > 1 && L[i] !== 0 && L[i] !== L[i - 2]) v += A[i - 2][t - 1]; A[i][t] = v * P[t][L[i]]; } const p = A[3][4] + A[4][4];
    s('Take the best symbol of each frame', 'b_t = argmax P_t', ['P'], { b: [b.map(i => S[i]), 'raw reading', { ty: 'text' }] }, `“${b.map(i => S[i]).join('')}”`);
    s('Join repeats', 'j = b without repeated neighbours', ['b'], { j: [jn.map(i => S[i]), 'each run of equal symbols counts once', { ty: 'text' }] }, '');
    s('Remove blanks', 'y = j without –', ['j'], { y: [jn.filter(i => i).map(i => S[i]).join('') || '(empty)', 'the word', { ty: 'text' }] }, 'A blank between two equal letters keeps both, as in “ll”.');
    s('For training: all ways to say “ab”', 'α_{i,t} = (α_{i,t−1} + α_{i−1,t−1} + α_{i−2,t−1}) · P_t[symbol i]', ['P'], { α: [A, 'probability of having read the first i symbols of –a–b– after t frames', { d: 4, ...rl }] }, 'The jump over a blank (i − 2) is allowed between different letters only.', (i, j) => `reaches ${N4(A[i][j])}`);
    s('Loss', 'p = α_{4,5} + α_{5,5},   L = −ln p', ['α'], { p: [p, 'probability of the word over all alignments', { d: 4 }], L: [-Math.log(p), 'CTC loss', { d: 4 }] }, 'Nobody has to mark where a letter starts.');
  }
});

add('rvq', {
  t: 'Residual vector quantization: sound as whole numbers',
  task: 'An audio codec describes each short piece of sound by a vector. The nearest entry of a codebook is stored as a number, then the rest is described by a second codebook, and so on. Each stage makes the sound finer.',
  ctl: [{ k: 'K', label: 'Stages', v: 3, o: [[1, '1'], [2, '2'], [3, '3']] }],
  given: () => ({ v: [[0.82, -0.47], 'Vector of one frame (80 ms of sound).', { d: 2 }], 'C_1': [[[0.9, -0.3], [-0.5, 0.6], [0.2, 0.9], [-0.8, -0.7]], 'First codebook.', { d: 2 }], 'C_2': [[[0.1, 0.2], [-0.1, -0.2], [0.2, -0.1], [-0.2, 0.1]], 'Second codebook: smaller values.', { d: 2 }], 'C_3': [[[0.03, 0.04], [-0.03, 0.05], [0.04, -0.03], [-0.02, -0.05]], 'Third codebook: smaller still.', { d: 2 }] }),
  run(g, c, s) {
    let r = g.v, q = [0, 0]; const ix = [], er = [norm(r)];
    s('Start', 'r = v,   q̂ = 0', ['v'], { r: [r, 'what still has to be described'], 'q̂': [q, 'what the listener has so far'] }, '');
    for (let k = 1; k <= c.K; k++) { const C = g['C_' + k], d = C.map(e => norm(e.map((x, i) => x - r[i]))), b = d.indexOf(Math.min(...d)), r0 = r; ix.push(b); q = q.map((x, i) => x + C[b][i]); r = r.map((x, i) => x - C[b][i]); er.push(norm(r)); s(`Stage ${k}: find the nearest entry and subtract it`, `d = ‖C_${k} − r‖,   q̂ ← q̂ + C_${k}[argmin d],   r ← r − C_${k}[argmin d]`, ['r', 'C_' + k, 'q̂'], { d: [d, 'distance to each entry; the framed one is stored', { hl: (i, j) => j === b }], 'q̂': [q], r: [r] }, `code ${b}. The error falls from ${N4(norm(r0))} to ${N4(norm(r))}`, { r: (i, j) => `${N3(r0[j])} − (${N2(C[b][j])}) = ${N3(r[j])}` }); }
    s('What is sent', 'codes = argmin d of every stage', ['d'], { codes: [ix, 'one number for each stage', 'int32'], e: [er, 'length of the error after 0, 1, 2 … stages', { d: 4 }] }, `${c.K} × 2 bits here. Mimi: 8 stages × 11 bits × 12.5 frames per second = 1.1 kbit/s.`);
  }
});

add('diffusion', {
  t: 'One step of diffusion with guidance',
  task: 'The network looks at a noisy picture and guesses the noise in it, once with the text and once without. The difference is exaggerated so that the picture follows the text. Then a part of the noise is removed.',
  ctl: [{ k: 'w', label: 'Guidance', v: 4, o: [[1, '1 (none)'], [4, '4'], [8, '8']] }],
  given: () => ({ 'x_t': [[[0.9, -0.4], [1.3, 0.2]], 'Noisy picture, 2 × 2 pixels.', { d: 2 }], 'ε_u': [[[0.5, -0.6], [0.8, 0.1]], 'Noise guessed without the text.', { d: 2 }], 'ε_c': [[[0.4, -0.5], [0.9, 0.3]], 'Noise guessed with the text “a red boat”.', { d: 2 }], ā: [[0.5, 0.7], 'Share of the picture (squared) at this step and at the next.', { d: 2, c: ['now', 'next'] }] }),
  run({ 'x_t': x, 'ε_u': u, 'ε_c': e, ā: a }, c, s) {
    const E = zip(u, e, (p, q) => p + c.w * (q - p)), x0 = zip(x, E, (p, q) => (p - Math.sqrt(1 - a[0]) * q) / Math.sqrt(a[0])), xp = zip(x0, E, (p, q) => Math.sqrt(a[1]) * p + Math.sqrt(1 - a[1]) * q);
    s('What did the text change?', 'Δ = ε_c − ε_u', ['ε_c', 'ε_u'], { Δ: [zip(e, u, (p, q) => p - q), 'direction of the text', { d: 2 }] }, '');
    s('Exaggerate it', 'ε̂ = ε_u + w · Δ', ['ε_u', 'Δ'], { 'ε̂': [E, 'guided noise', { d: 2 }] }, `w = ${c.w}. The network runs twice for every step.`, (i, j) => `${N2(u[i][j])} + ${c.w} · (${N2(e[i][j] - u[i][j])}) = ${N2(E[i][j])}`);
    s('Guess the clean picture', 'x̂_0 = @{x_t − √(1 − ā_{now}) · ε̂}{√ā_{now}}', ['x_t', 'ε̂', 'ā'], { 'x̂_0': [x0, 'what the picture would be if the guess were right'] }, `√(1 − ${N2(a[0])}) = ${N3(Math.sqrt(1 - a[0]))},  √${N2(a[0])} = ${N3(Math.sqrt(a[0]))}`, (i, j) => `(${N2(x[i][j])} − ${N3(Math.sqrt(1 - a[0]))} · (${N2(E[i][j])})) / ${N3(Math.sqrt(a[0]))} = ${N3(x0[i][j])}`);
    s('Go to the next noise level', 'x_{next} = √ā_{next} · x̂_0 + √(1 − ā_{next}) · ε̂', ['x̂_0', 'ε̂', 'ā'], { 'x_{next}': [xp, 'slightly cleaner picture'] }, 'This is DDIM: no new noise is added, so the same start gives the same picture.');
    s('The same step in flow matching', 'v = ε̂ − x̂_0,   x ← x + Δt · v', ['ε̂', 'x̂_0'], { v: [zip(E, x0, (p, q) => p - q), 'speed of the straight path between picture and noise'] }, 'Newer models predict v directly. The paths are straighter, so fewer steps are enough.');
  }
});

add('wer', {
  t: 'Word error rate: how many edits to the right sentence?',
  task: 'A transcript is compared with what was said. The smallest number of insertions, deletions and substitutions is found with a table that is filled from the top left.',
  given: () => ({ ref: [['the', 'red', 'boat', 'sails', 'home'], 'What was said.', { ty: 'text' }], hyp: [['the', 'bread', 'boat', 'home', 'now'], 'What the model wrote.', { ty: 'text' }] }),
  run({ ref, hyp }, c, s) {
    const R = ref.length, H = hyp.length, D = range(R + 1).map(i => range(H + 1).map(j => i ? j ? 0 : i : j)); for (let i = 1; i <= R; i++) for (let j = 1; j <= H; j++) D[i][j] = Math.min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1));
    let i = R, j = H; const P = [], path = new Set(); while (i || j) { path.add(i + ',' + j); if (i && j && D[i][j] === D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1)) { P.unshift(ref[i - 1] === hyp[j - 1] ? '=' : 'S'); i--; j--; } else if (i && D[i][j] === D[i - 1][j] + 1) { P.unshift('D'); i--; } else { P.unshift('I'); j--; } } path.add('0,0'); const k = q => P.filter(v => v === q).length, o = { ty: 'int32', r: ['∅', ...ref], c: ['∅', ...hyp] };
    s('Start with empty sentences', 'D[i, 0] = i,   D[0, j] = j', ['ref', 'hyp'], { D: [D.map((r, a) => r.map((v, b) => a && b ? 0 : v)), 'edits between the first i and the first j words', o] }, 'From nothing to three words takes three insertions.');
    s('Fill the table', 'D[i, j] = min(D[i−1, j] + 1,   D[i, j−1] + 1,   D[i−1, j−1] + [words differ])', ['D', 'ref', 'hyp'], { D: [D, null, { ...o, hl: (a, b) => path.has(a + ',' + b) }] }, 'delete, insert, or substitute', (a, b) => a && b ? `min(${D[a - 1][b]} + 1, ${D[a][b - 1]} + 1, ${D[a - 1][b - 1]} + ${ref[a - 1] === hyp[b - 1] ? 0 : 1}) = ${D[a][b]}` : 'border');
    s('Walk back along the best path', 'ops = moves from D[R, H] to D[0, 0]', ['D'], { ops: [P, '= right, S substituted, D deleted, I inserted; the path is framed in D', { ty: 'label' }] }, '');
    s('Divide', 'WER = @{S + D + I}{words in ref}', ['ops', 'ref'], { WER: [D[R][H] / R, 'word error rate; it can exceed 1', { d: 2 }] }, `(${k('S')} + ${k('D')} + ${k('I')}) / ${R} = ${N2(D[R][H] / R)}. BLEU, ROUGE and the character error rate count in similar ways.`);
  }
});

/* ------------------------------------------------------------------ cameras */
add('demosaic', {
  t: 'Demosaicing: two thirds of every photo are guessed',
  task: 'Behind each pixel of a sensor sits one colour filter. The missing two colours are filled in from the neighbours. The simplest way is to average; a better one looks at the brightness as well.',
  given: () => ({ S: [[[40, 90, 42, 94], [88, 20, 92, 22], [44, 96, 180, 200], [90, 24, 198, 110]], 'Raw values of the sensor.', { ty: 'int32' }] }),
  run({ S }, c, s) {
    const F = range(4).map(i => range(4).map(j => i % 2 ? (j % 2 ? 'B' : 'G') : (j % 2 ? 'G' : 'R'))), get = (i, j, k) => { const a = []; for (let y = i - 1; y <= i + 1; y++) for (let x = j - 1; x <= j + 1; x++) if (y >= 0 && x >= 0 && y < 4 && x < 4 && F[y][x] === k) a.push([S[y][x], Math.abs(y - i) + Math.abs(x - j)]); const m = Math.min(...a.map(v => v[1])); const near = F[i][j] === k ? a.filter(v => v[1] === 0) : a.filter(v => v[1] === (k === 'G' ? 1 : m)); return mean((near.length ? near : a).map(v => v[0])); }, P = k => range(4).map(i => range(4).map(j => F[i][j] === k ? S[i][j] : get(i, j, k))), Rr = P('R'), G = P('G'), B = P('B'), i = 2, j = 2, gb = mean([S[1][2], S[2][1], S[2][3], S[3][2]]), lap = S[2][2] - mean([S[0][2], S[2][0]]);
    s('Which filter sits where?', 'F = Bayer pattern', ['S'], { F: [F, 'R G / G B, repeated', { ty: 'label' }] }, 'Half of the pixels are green, because the eye sees detail mainly in green.');
    s('Fill in green', 'G = S where F = G,   mean of the direct neighbours elsewhere', ['S', 'F'], { G: [G, 'green picture; measured pixels are framed', { d: 1, hl: (a, b) => F[a][b] === 'G' }] }, '');
    s('Fill in red and blue', 'R, B = the same with their own neighbours', ['S', 'F'], { R: [Rr, 'red picture', { d: 1, hl: (a, b) => F[a][b] === 'R' }], B: [B, 'blue picture', { d: 1, hl: (a, b) => F[a][b] === 'B' }] }, 'Only one pixel in four was measured.');
    s('Look at the bright corner', 'g = mean of the four green neighbours of pixel (3, 3)', ['S'], { g: [gb, 'plain average', { d: 1 }] }, 'The pixel lies on an edge, so the average mixes bright and dark.');
    s('Correct with the measured colour', "g' = g + ½ · (S − mean of the red pixels two away)", ['g', 'S'], { "g'": [gb + lap / 2, 'edge-aware value', { d: 1 }] }, `${N1(gb)} + ½ · (${S[2][2]} − ${N1(mean([S[0][2], S[2][0]]))}) = ${N1(gb + lap / 2)}. If red is brighter here than nearby, green probably is too.`);
  }
});

add('isp', {
  t: 'From raw to screen: five small steps for one patch',
  task: 'A camera counts light. Before a person can look at the numbers, the black level is subtracted, the colour of the lamp is removed, the sensor’s colours are translated, and a curve makes room for the shadows.',
  given: () => ({ X: [[[300, 520, 240], [900, 1800, 760], [140, 200, 130]], 'Three pixels as raw numbers (12 bits).', { ty: 'int32', r: ['skin', 'wall', 'shadow'], c: ['R', 'G', 'B'] }], k: [64, 'Black level: what the sensor says in the dark.', 'int32'], w: [[2.0, 1.0, 2.4], 'White balance: factors that make the grey wall grey.', { d: 1, c: ['R', 'G', 'B'] }], M: [[[1.6, -0.4, -0.2], [-0.3, 1.5, -0.2], [0.0, -0.5, 1.5]], 'Colour matrix: sensor colours to screen colours.', { d: 1 }] }),
  run({ X, k, w, M }, c, s) {
    const o = { r: ['skin', 'wall', 'shadow'], c: ['R', 'G', 'B'] }, L = map(X, v => Math.max(0, v - k) / (4095 - k)), W = L.map(r => r.map((v, j) => Math.min(1, v * w[j]))), C = map(mul(W, T(M)), v => clip(v, 0, 1)), E = map(C, v => v * 2), G = map(E, v => { const u = clip(v, 0, 1); return u <= 0.0031308 ? 12.92 * u : 1.055 * u ** (1 / 2.4) - 0.055; });
    s('Subtract the black level', 'L = @{X − k}{4095 − k}', ['X', 'k'], { L: [L, 'light on a scale from 0 to 1', { d: 4, ...o }] }, '', (i, j) => `(${X[i][j]} − ${k}) / ${4095 - k} = ${N4(L[i][j])}`);
    s('White balance', 'W = L · w', ['L', 'w'], { W: [W, 'the wall has about equal values now', { d: 4, ...o }] }, '');
    s('Translate the colours', 'C = W M^T', ['W', 'M'], { C: [C, 'colours of the screen', { d: 4, ...o }] }, 'Each row of M adds up to about 1, so grey stays grey.', (i, j) => `${W[i].map((v, q) => `(${N3(v)})(${N1(M[j][q])})`).join(' + ')} = ${N4(C[i][j])}`);
    s('Expose', 'E = 2 · C', ['C'], { E: [E, 'one stop brighter', { d: 4, ...o }] }, 'Everything up to here is linear: twice the light gives twice the number.');
    s('Gamma', 'V = 1.055 · E^{1/2.4} − 0.055', ['E'], { V: [G, 'values with room for the shadows', o] }, 'Below 0.0031 a straight line is used instead.');
    s('Eight bits', 'P = round(255 · V)', ['V'], { P: [map(G, v => Math.round(255 * v)), 'pixel in the file', { ty: 'uint8', ...o }] }, 'Now the numbers are made for the eye, and computing with light has to happen before this step.');
  }
});

add('hdr', {
  t: 'HDR: one picture out of three exposures',
  task: 'A short exposure keeps the sky, a long one the shadows. Each value is divided by its exposure time to get back to light. Then the three are averaged, and values that are nearly black or nearly full count little.',
  given: () => ({ Z: [[[0.02, 0.30, 0.90], [0.08, 1.00, 1.00], [0.32, 1.00, 1.00]], 'Three exposures (rows) of three pixels, from 0 to 1.', { d: 2, r: ['1/400 s', '1/100 s', '1/25 s'], c: ['shadow', 'wall', 'sky'] }], t: [[0.0025, 0.01, 0.04], 'Exposure times in seconds.', { d: 4 }] }),
  run({ Z, t }, c, s) {
    const o = { r: ['1/400 s', '1/100 s', '1/25 s'], c: ['shadow', 'wall', 'sky'] }, E = Z.map((r, i) => r.map(v => v / t[i])), W = map(Z, v => v >= 0.98 ? 0 : Math.min(v, 1 - v) * 2 + 0.01), S = T(W).map(sum), R = T(E).map((r, j) => dot(r, T(W)[j]) / S[j]), L = R.map(v => v / 200), Q = L.map(v => v / (1 + v));
    s('Back to light', 'E = @{Z}{t}', ['Z', 't'], { E: [E, 'light per second; the rows should agree where nothing is cut off', { d: 1, ...o }] }, '', (i, j) => `${N2(Z[i][j])} / ${t[i]} = ${N1(E[i][j])}`);
    s('How far can each value be trusted?', 'W = 2 · min(Z, 1 − Z) + 0.01,   0 if Z is full', ['Z'], { W: [W, 'highest in the middle of the range', { d: 2, ...o }] }, 'A full pixel only says “at least this bright”.');
    s('Weighted mean', 'H = @{Σ W ⊙ E}{Σ W}', ['W', 'E'], { H: [R, 'light of the scene', { d: 1, c: o.c }] }, `from darkest to brightest: a factor of ${N0(Math.max(...R) / Math.min(...R))}`);
    s('Normalise', 'L = @{H}{200}', ['H'], { L: [L, 'relative to what should become middle grey', { d: 3, c: o.c }] }, '');
    s('Fit it onto a screen', 'D = @{L}{1 + L}', ['L'], { D: [Q, 'tone-mapped value below 1', { d: 3, c: o.c }] }, 'Dark values hardly change, bright ones are pressed together and never cut.', (i, j) => `${N3(L[j])} / (1 + ${N3(L[j])}) = ${N3(Q[j])}`);
  }
});

add('burst', {
  t: 'Burst merging: many short frames, one clean picture',
  task: 'Averaging N frames makes the noise smaller by √N. If something has moved, averaging would make ghosts. So each frame is compared with the first, and pixels that differ by more than the noise can explain get little weight.',
  ctl: [{ k: 'r', label: 'Merging', v: 1, o: [[1, 'Careful (weights)'], [0, 'Plain average']] }],
  given: () => ({ F: [[[50, 52, 48, 120], [53, 49, 51, 118], [47, 51, 50, 60], [51, 48, 53, 58]], 'Four frames (rows) of four pixels. In pixel 4 something moved away.', { ty: 'int32', r: range(4).map(i => 'frame ' + (i + 1)), c: range(4).map(i => 'px ' + (i + 1)) }], σ: [3, 'Noise of a single frame.', { d: 1 }] }),
  run({ F, σ: sg0 }, c, s) {
    const o = { r: range(4).map(i => 'frame ' + (i + 1)), c: range(4).map(i => 'px ' + (i + 1)) }, D = F.map(r => r.map((v, j) => v - F[0][j])), W = map(D, d => c.r ? 1 / (1 + (Math.max(0, Math.abs(d) - 2 * sg0) / sg0) ** 2) : 1), S = T(W).map(sum), M = T(F).map((r, j) => dot(r, T(W)[j]) / S[j]), q = T(W).map(r => sg0 * Math.sqrt(sum(r.map(v => v * v))) / sum(r));
    s('Compare with the first frame', 'D = F − F_1', ['F'], { D: [D, 'difference; the frames are already aligned', { ty: 'int32', ...o }] }, '');
    s('Noise or motion?', c.r ? 'W = @{1}{1 + (@{max(0, |D| − 2σ)}{σ})^2}' : 'W = 1', c.r ? ['D', 'σ'] : ['D'], { W: [W, 'weight of each pixel', o] }, c.r ? 'Differences up to 2σ are taken for noise.' : 'Every frame counts the same.', (i, j) => `|D| = ${Math.abs(D[i][j])} → ${N3(W[i][j])}`);
    s('Average', 'M = @{Σ_f W ⊙ F}{Σ_f W}', ['W', 'F'], { M: [M, 'merged picture', { d: 1, c: o.c }] }, `plain average: ${list(T(F).map(mean), 1)}`);
    s('Noise that is left', 'σ_M = σ · @{√(Σ W^2)}{Σ W}', ['W', 'σ'], { 'σ_M': [q, 'noise of each merged pixel', { d: 2, c: o.c }] }, `at best σ / √4 = ${N2(sg0 / 2)}. Where something moved, less is averaged and more noise stays.`);
  }
});

add('denoise', {
  t: 'Denoising: whom do you ask for advice?',
  task: 'A noisy pixel is replaced by an average of its neighbours. A blur asks everyone nearby and smears edges. The bilateral filter asks only those that are near and also similar.',
  ctl: [{ k: 'm', label: 'Filter', v: 'bi', o: [['blur', 'Gaussian blur'], ['bi', 'Bilateral']] }, { k: 'h', label: 'Tolerance in brightness', v: 15, o: [[5, '5'], [15, '15'], [60, '60']] }],
  given: () => ({ x: [[20, 24, 18, 22, 80, 78, 84, 79], 'A row of pixels: dark, then bright, with noise.', { ty: 'int32' }] }),
  run({ x }, c, s) {
    const N = 8, D = range(N).map(i => range(N).map(j => Math.exp(-((i - j) ** 2) / 4.5))), S = range(N).map(i => range(N).map(j => c.m === 'bi' ? Math.exp(-((x[i] - x[j]) ** 2) / (2 * c.h ** 2)) : 1)), W0 = zip(D, S, (a, b) => a * b), W = W0.map(r => r.map(v => v / sum(r))), y = W.map(r => dot(r, x)), o = { d: 2, r: range(N).map(i => 'px ' + (i + 1)) };
    s('Who is near?', 'D_{ij} = e^{−(i − j)^2 / 4.5}', ['x'], { D: [D, 'weight by distance', o] }, 'Each row shows whom one pixel asks.');
    s('Who is similar?', c.m === 'bi' ? 'S_{ij} = e^{−(x_i − x_j)^2 / (2h^2)}' : 'S = 1', ['x'], { S: [S, 'weight by brightness', o] }, c.m === 'bi' ? `h = ${c.h}. The two sides of the edge no longer talk to each other.` : 'A blur does not look at the brightness.', (i, j) => `x_i = ${x[i]}, x_j = ${x[j]} → ${N3(S[i][j])}`);
    s('Combine and normalise', 'W = @{D ⊙ S}{row sums}', ['D', 'S'], { W: [W, 'each row adds up to 1', o] }, '');
    s('Average', 'y = W x', ['W', 'x'], { y: [y, 'denoised row', { d: 1 }] }, `step at the edge: ${x[4] - x[3]} before, ${N1(y[4] - y[3])} after`, (i, j) => `Σ W_{${j + 1},:} · x = ${N1(y[j])}`);
  }
});

add('deblur', {
  t: 'Deblurring: divide the blur out, carefully',
  task: 'A blur is a multiplication in the world of frequencies, so it can be undone by a division. Where the blur has almost erased a frequency, the division would blow up the noise. The Wiener filter holds back there.',
  ctl: [{ k: 'K', label: 'Caution K', v: 0.01, o: [[0, '0 (plain division)'], [0.01, '0.01'], [0.1, '0.1']] }],
  given: () => ({ x: [[0, 0, 1, 1, 0, 0, 0.5, 0], 'The sharp signal, unknown in real life.', { d: 1 }], k: [[0.5, 0.25, 0, 0, 0, 0, 0, 0.25], 'The blur: half stays, a quarter goes to each side.', { d: 2 }], r: [[0.01, -0.02, 0.015, 0, -0.01, 0.02, -0.015, 0.005], 'Noise of the camera.', {}] }),
  run({ x, k, r }, c, s) {
    const N = 8, ft = a => range(N).map(q => [sum(a.map((v, i) => v * Math.cos(2 * Math.PI * q * i / N))), -sum(a.map((v, i) => v * Math.sin(2 * Math.PI * q * i / N)))]), it = A => range(N).map(i => sum(A.map((v, q) => v[0] * Math.cos(2 * Math.PI * q * i / N) - v[1] * Math.sin(2 * Math.PI * q * i / N))) / N), Y = range(N).map(i => sum(range(N).map(j => k[j] * x[(i - j + N) % N])) + r[i]), Kf = ft(k), Yf = ft(Y), W = Kf.map(v => { const m = v[0] ** 2 + v[1] ** 2; return m + c.K < 1e-12 ? 0 : v[0] / (m + c.K); }), Z = it(Yf.map((v, q) => [v[0] * W[q], v[1] * W[q]])), fq = { c: range(N).map(q => 'freq ' + q) };
    s('What the camera records', 'y = k * x + r', ['k', 'x', 'r'], { y: [Y, 'blurred and noisy'] }, 'The star is a convolution (around the corner here).');
    s('Go to frequencies', 'Y = |FFT(y)|,   H = FFT(k)', ['y', 'k'], { Y: [Yf.map(v => Math.hypot(...v)), 'strength of each frequency in the photo', fq], H: [Kf.map(v => v[0]), 'what the blur lets through', fq] }, 'Frequency 4 is the finest detail. The blur has erased it.');
    s('Build the filter', 'G = @{H}{H^2 + K}', ['H'], { G: [W, 'factor for each frequency', fq] }, `K = ${c.K}. For K = 0 this is 1/H; where H is exactly 0 nothing can be done, and 0 is used.`, (i, j) => `${N3(Kf[j][0])} / (${N3(Kf[j][0] ** 2)} + ${c.K}) = ${N3(W[j])}`);
    s('Multiply and go back', 'x̂ = FFT^{−1}(G · FFT(y))', ['G', 'y'], { 'x̂': [Z, 'restored signal'] }, '');
    s('Compare', 'e = x̂ − x', ['x̂', 'x'], { e: [Z.map((v, i) => v - x[i]), 'what is still wrong'], errors: [[Math.sqrt(mse(Y, x)), Math.sqrt(mse(Z, x))], 'root mean square error', { c: ['blurred', 'restored'] }] }, '');
  }
});

add('homography', {
  t: 'Homography: four points decide how two photos fit',
  task: 'Two photos taken from the same spot are related by a 3 × 3 matrix. Four pairs of matching points give eight equations for its eight unknown numbers. Then every pixel can be moved.',
  given: () => ({ P: [[[0, 0], [100, 0], [100, 80], [0, 80]], 'Four points in the first photo.', { d: 0, c: ['x', 'y'] }], Q: [[[12, 6], [105, 14], [98, 92], [8, 80]], 'The same points in the second photo.', { d: 0, c: ['x', 'y'] }], p: [[50, 40], 'A point to move: the middle.', { d: 0, c: ['x', 'y'] }] }),
  run({ P, Q, p }, c, s) {
    const A = [], b = []; P.forEach(([x, y], i) => { const [u, v] = Q[i]; A.push([x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(u, v); }); const h = inv(A).map(r => dot(r, b)), H = [h.slice(0, 3), h.slice(3, 6), [h[6], h[7], 1]], f = ([x, y]) => H.map(r => r[0] * x + r[1] * y + r[2]), q = f(p);
    s('Two equations for each pair', 'u · (g x + h y + 1) = a x + b y + c,   the same for v', ['P', 'Q'], { A: [A, '8 equations (rows) for 8 unknowns (columns)', { d: 0, c: ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'] }], r: [b, 'right-hand side: the coordinates in Q', { d: 0 }] }, '');
    s('Solve', 'h = A^{−1} r', ['A', 'r'], { h: [h, 'the eight numbers', { d: 5 }] }, 'With more pairs one uses least squares, and RANSAC to throw out false pairs.');
    s('Write them as a matrix', 'H = [a, b, c;  d, e, f;  g, h, 1]', ['h'], { H: [H, 'homography', { d: 5 }] }, 'The last row makes parallel lines meet, as in a real photo.');
    s('Move a point', 'q = H · (x, y, 1)^T', ['H', 'p'], { q: [q, 'three numbers', { d: 3 }] }, '');
    s('Divide by the last one', 'u = @{q_1}{q_3},   v = @{q_2}{q_3}', ['q'], { uv: [[q[0] / q[2], q[1] / q[2]], 'position in the second photo', { d: 2, c: ['u', 'v'] }] }, `the plain average of the four corners would be ${N2(mean(Q.map(r => r[0])))}, ${N2(mean(Q.map(r => r[1])))}`);
  }
});

add('psnr', {
  t: 'PSNR and SSIM: how good is the copy?',
  task: 'PSNR looks at the squared difference of every pixel. SSIM compares brightness, contrast and structure of small windows, which is closer to what a person notices.',
  ctl: [{ k: 'd', label: 'Damage', v: 'noise', data: 1, o: [['noise', 'noise'], ['bright', 'slightly brighter'], ['blur', 'blurred']] }],
  given: c => ({ X: [[[52, 55, 61, 66], [70, 61, 64, 73], [63, 59, 55, 90], [67, 85, 90, 109]], 'Original window.', { ty: 'int32' }], Y: [{ noise: [[60, 47, 69, 58], [62, 69, 56, 81], [71, 51, 63, 82], [59, 93, 82, 117]], bright: [[60, 63, 69, 74], [78, 69, 72, 81], [71, 67, 63, 98], [75, 93, 98, 117]], blur: [[60, 60, 63, 66], [62, 61, 65, 70], [68, 68, 75, 82], [69, 75, 86, 98]] }[c.d], 'Damaged window.', { ty: 'int32' }] }),
  run({ X, Y }, c, s) {
    const m = mse(X, Y), mx = mean(X), my = mean(Y), vx = mean(map(X, v => (v - mx) ** 2)), vy = mean(map(Y, v => (v - my) ** 2)), cv = mean(zip(X, Y, (a, b) => (a - mx) * (b - my))), C1 = 6.5025, C2 = 58.5225, l = (2 * mx * my + C1) / (mx ** 2 + my ** 2 + C1), cs = (2 * cv + C2) / (vx + vy + C2);
    s('Difference', 'D = Y − X', ['Y', 'X'], { D: [zip(Y, X, (a, b) => a - b), 'error of each pixel', 'int32'] }, '');
    s('PSNR', 'MSE = mean(D^2),   PSNR = 10 · log_{10} @{255^2}{MSE}', ['D'], { MSE: [m, 'mean squared error', { d: 2 }], PSNR: [m ? 10 * Math.log10(65025 / m) : 99, 'in decibels; above 40 the difference is hard to see', { d: 2 }] }, '');
    s('Statistics of both windows', 'μ = mean,   σ^2 = variance,   σ_{xy} = covariance', ['X', 'Y'], { μ: [[mx, my], 'brightness', { d: 2, c: ['X', 'Y'] }], 'σ^2': [[vx, vy], 'contrast', { d: 2, c: ['X', 'Y'] }], 'σ_{xy}': [cv, 'do they go up and down together?', { d: 2 }] }, '');
    s('Brightness term', 'l = @{2 μ_x μ_y + C_1}{μ_x^2 + μ_y^2 + C_1}', ['μ'], { l: [l, '1 if both are equally bright', { d: 4 }] }, 'C_1 = 6.5 only avoids a division by zero.');
    s('Contrast and structure', 'c = @{2 σ_{xy} + C_2}{σ_x^2 + σ_y^2 + C_2}', ['σ_{xy}', 'σ^2'], { c: [cs, '1 if the pattern is the same', { d: 4 }] }, '');
    s('SSIM', 'SSIM = l · c', ['l', 'c'], { SSIM: [l * cs, 'averaged over all windows of the picture', { d: 4 }] }, 'Compare noise and brightness: the MSE is the same (64), the SSIM is not.');
  }
});
})();
