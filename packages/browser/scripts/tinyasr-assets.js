// TelegramMessenger/TinyASR models/ at 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239.
// The worker fetches exact gzip bytes for packs. TinyLID is served unpacked.
// Silero comes from silero-vad 6.2.0 (silero_vad/data/silero_vad.onnx).
function asset(bytes, sha256, rawBytes = bytes, rawSha256 = sha256) {
  return Object.freeze({ bytes, sha256, rawBytes, rawSha256 });
}

export const ASSETS = Object.freeze({
  "silero_vad.onnx": asset(
    2327524, "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
  ),
  "tinylid.bin": asset(
    4443098, "fd4535843d26625a3267b5ca269e145007c62188da718672930bb409653e64bc",
  ),
  "fr-de.tzf.gz": asset(
    32274593, "bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226",
    37013290, "18d414e8063fc51930fde88790432d1072043f8a23962c494371471d3cdbb4dc",
  ),
  "en-ru-uk.tzf.gz": asset(
    33400935, "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53",
    38257705, "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69",
  ),
  "en-es-it-pt.tzf.gz": asset(
    32201841, "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20",
    36923569, "93d31b5893148bc52012611ad0075fd84d1b51eee5b32bac8fca39fa1c8afdf3",
  ),
});
