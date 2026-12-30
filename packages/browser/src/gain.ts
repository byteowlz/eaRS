// Same 20 ms meter and 1.2 s hold as src/server/moonshine/gain.rs.
// Operates on resampled 16 kHz audio, never on a caller's capture buffer.
export class AdaptiveGain {
	private energy = 0;
	private samples = 0;
	private levels = new Float32Array(8);
	private next = 0;
	private boost = 0;
	private inhibit = 0;
	private gain = 1;

	apply(pcm: Float32Array) {
		const frame = 320;
		for (let i = 0; i < pcm.length; i++) {
			const input = pcm[i];
			if (Math.abs(input) >= 0.035) {
				this.inhibit = 60;
				this.boost = 0;
				this.gain = 1;
			}
			this.energy += input * input;
			const target = this.boost ? 10 : 1;
			this.gain += Math.max(-9 / frame, Math.min(9 / frame, target - this.gain));
			pcm[i] = input * this.gain;
			if (++this.samples !== frame) continue;
			const rms = Math.sqrt(this.energy / frame);
			this.energy = this.samples = 0;
			if (this.inhibit) this.inhibit--;
			if (this.boost) this.boost--;
			if (!this.inhibit && rms >= 0.0001 &&
				this.levels.some(old => old >= 0.0001 && (old > rms * 2 || rms > old * 2)))
				this.boost = 60;
			this.levels[this.next] = rms;
			this.next = (this.next + 1) % this.levels.length;
		}
	}
}
