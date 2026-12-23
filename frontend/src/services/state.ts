// Small persisted UI preferences (localStorage only; nothing leaves the browser).
const PREFS_STORAGE_NAME = 'phantom.prefs.v1';
type Prefs = { device: string; mode: string; session: string | null };
function read(): Prefs {
  try { return { device: 'auto', mode: 'BALANCED', session: null, ...JSON.parse(localStorage.getItem(PREFS_STORAGE_NAME) || '{}') }; }
  catch { return { device: 'auto', mode: 'BALANCED', session: null }; }
}
function write(p: Partial<Prefs>) { localStorage.setItem(PREFS_STORAGE_NAME, JSON.stringify({ ...read(), ...p })); }

export const prefs = {
  device: () => read().device,
  setDevice: (d: string) => write({ device: d }),
  mode: () => read().mode,
  setMode: (m: string) => write({ mode: m }),
  clear: () => localStorage.removeItem(PREFS_STORAGE_NAME),
};
export const getCurrentSession = () => read().session;
export const setCurrentSession = (id: string | null) => write({ session: id });
