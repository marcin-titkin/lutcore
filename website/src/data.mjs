// Numbers from README.md / RESULTS.md (measured by the author, 2026-12-23/24, llama.cpp e3473aa5c & stamsam/llama.cpp prism 78011e4). Shared by both languages.
export const REPO = 'https://github.com/marcin-titkin/lutcore';
export const SUPPORT = 'https://buymeacoffee.com/lutcore';
export const AUTHOR = { name: 'Marcin Titkin', url: 'https://titkin.com', github: 'https://github.com/marcin-titkin' };
export const MODEL = 'https://huggingface.co/boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF';
export const MODEL_MAPLE = 'https://huggingface.co/boro64/Maple-Preview-20B-A1B-GGUF';

export const BENCH = [
  { cooling: 'closed', engine: 'llama.cpp', mode: 'cpu', threads: 3, avg: 4.96 },
  { cooling: 'closed', engine: 'lutcore', mode: 'cpu', threads: 3, avg: 15.39, p50: [15.82], best: 17.5, temp: [68, 86] },
  { cooling: 'fan', engine: 'llama.cpp', mode: 'vulkan', avg: 5.47, temp: [70, 66] },
  { cooling: 'fan', engine: 'llama.cpp', mode: 'cpu', threads: 4, avg: 6.4, temp: [49, 67] },
  { cooling: 'fan', engine: 'lutcore', mode: 'cpu', threads: 3, avg: 17.09, avgMax: 17.39, p50: [17.13, 17.55], best: 20.2, temp: [53, 72] },
  { cooling: 'maple', engine: 'llama.cpp (prism)', mode: 'cpu', threads: 3, avg: 31.28 },
  { cooling: 'maple', engine: 'llama.cpp (prism)', mode: 'cpu', threads: 4, avg: 33.57 },
  { cooling: 'maple', engine: 'lutcore (pos=1024)', mode: 'cpu', threads: 3, avg: 50.87, p50: [51.89], best: 53.06, temp: [66, 70] },
  { cooling: 'maple', engine: 'lutcore (pos=24)', mode: 'cpu', threads: 3, avg: 63.87, p50: [64.45], best: 65.92, temp: [67, 79] },
];

// CPU configuration of each engine under the given cooling / model.
export const RACE = {
  closed: { lut: { threads: 3, tps: 15.39 }, llama: { threads: 3, tps: 4.96 } },
  fan: { lut: { threads: 3, tps: 17.09 }, llama: { threads: 4, tps: 6.4 } },
  maple: { lut: { threads: 3, tps: 63.87 }, llama: { threads: 3, tps: 31.28 } },
};

// CPU flags checked by install.sh.
export const ISA = ['avx2', 'f16c', 'fma', 'bmi1', 'bmi2', 'movbe'];

export const DISTROS = [
  ['Ubuntu / Debian', 'sudo apt update && sudo apt install -y build-essential curl git poppler-utils'],
  ['Fedora', 'sudo dnf install -y gcc-c++ make curl git poppler-utils'],
  ['Arch', 'sudo pacman -S --needed base-devel curl git poppler'],
];
