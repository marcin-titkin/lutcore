// Numbers from README.md (measured by the author, 2026-12-23, llama.cpp e3473aa5c). Shared by both languages.
export const REPO = 'https://github.com/marcin-titkin/lutcore';
export const SUPPORT = 'https://buymeacoffee.com/lutcore';
export const AUTHOR = { name: 'Marcin Titkin', url: 'https://titkin.com', github: 'https://github.com/marcin-titkin' };
export const MODEL = 'https://huggingface.co/boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF';

export const BENCH = [
  { cooling: 'closed', engine: 'llama.cpp', mode: 'cpu', threads: 3, avg: 4.96 },
  { cooling: 'closed', engine: 'lutcore', mode: 'cpu', threads: 3, avg: 15.39, p50: [15.82], best: 17.5, temp: [68, 86] },
  { cooling: 'fan', engine: 'llama.cpp', mode: 'vulkan', avg: 5.47, temp: [70, 66] },
  { cooling: 'fan', engine: 'llama.cpp', mode: 'cpu', threads: 4, avg: 6.4, temp: [49, 67] },
  { cooling: 'fan', engine: 'lutcore', mode: 'cpu', threads: 3, avg: 17.09, avgMax: 17.39, p50: [17.13, 17.55], best: 18.17, temp: [53, 72] },
];

// CPU configuration of each engine under the given cooling.
export const RACE = {
  closed: { lut: { threads: 3, tps: 15.39 }, llama: { threads: 3, tps: 4.96 } },
  fan: { lut: { threads: 3, tps: 17.09 }, llama: { threads: 4, tps: 6.4 } },
};

// CPU flags checked by install.sh.
export const ISA = ['avx2', 'f16c', 'fma', 'bmi1', 'bmi2', 'movbe'];

export const DISTROS = [
  ['Ubuntu / Debian', 'sudo apt update && sudo apt install -y build-essential curl git'],
  ['Fedora', 'sudo dnf install -y gcc-c++ make curl git'],
  ['Arch', 'sudo pacman -S --needed base-devel curl git'],
];
