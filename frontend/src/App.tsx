import { useEffect, useRef, useState } from "react";
import { Sound } from "./effects/sound";
import { Cloud, Gear, Hand, JutsuIcon, Speaker } from "./icons";
import { progress, type EngineEvent, type Jutsu } from "./protocol";
import { useEngine } from "./useEngine";

// The logo file is local only (see .gitignore), so the page must also build without it.
const [logo] = Object.values(import.meta.glob<string>("./assets/logo.png", { eager: true, query: "?url", import: "default" }));

/** Zodiac characters traditionally used for the hand seals. */
const KANJI: Record<string, string> = { tiger: "寅", hare: "卯", monkey: "申", ox: "丑", snake: "巳", cross: "十" };

function describe(event: EngineEvent | null, title: (id: string) => string): string {
  switch (event?.kind) {
    case "seal": return `${event.name} confirmed`;
    case "jutsu": return `${title(event.name)}!`;
    case "cooldown": return `${title(event.name)} is still recharging`;
    case "reset": return "Sequence dropped, start again";
    default: return "Hold the first seal of any Jutsu";
  }
}

export function App() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const { status, problem, state, notice, preview } = useEngine(canvas);
  const [jutsus, setJutsus] = useState<Jutsu[]>([]);
  const [sound, setSound] = useState<Sound | null>(null);
  const [showSeals, setShowSeals] = useState(true);

  useEffect(() => {
    if (jutsus.length > 0) return; // tried again on each connection change until it works
    fetch("/api/jutsus")
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setJutsus)
      .catch((e) => console.error("Could not load the Jutsu list", e));
  }, [status]);

  const title = (id: string) => jutsus.find((j) => j.id === id)?.name ?? id;
  const buffer = state?.buffer ?? [];
  const cast = state?.cast ?? null;
  const active = cast?.id ?? null;
  const castNumber = cast?.n;
  const doneOf = (j: Jutsu) => (active === j.id ? j.sequence.length : progress(j.sequence, buffer));
  const current = jutsus.find((j) => doneOf(j) > 0);
  const seen = state !== null && state.hands > 0;
  const percent = seen ? Math.round(state.confidence * 100) : 0;

  useEffect(() => {
    if (cast) sound?.play(cast.id, cast.age, cast.length);
    // Only a new cast may start a sound, not every frame of it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [castNumber]);

  const toggleSound = () => { // browsers allow sound only after a click
    sound?.close();
    setSound(sound ? null : new Sound());
  };

  const toggleFullScreen = () => {
    const change = document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
    change.catch((e) => console.warn("Full screen was refused", e));
  };

  return (
    <div className="page">
      <header>
        {logo && <img className="logo" src={logo} alt="" style={{ objectFit: "contain" }} />}
        <h1>Hand Seal Jutsu</h1>
        {state && <p className="link">Live: {Math.round(state.fps)} FPS <i /> Model: v{String(state.model).padStart(3, "0")}</p>}
        <p className={`chip engine ${status}`}>
          {status === "live" ? "Engine Online" : status === "lost" ? "Engine Offline" : "Starting"}
        </p>
        <button type="button" className="chip" onClick={toggleSound} aria-pressed={sound !== null}>
          <Speaker on={sound !== null} />{sound ? "Sound On" : "Sound Off"}
        </button>
        <details className="settings">
          <summary className="chip" aria-label="Settings"><Gear /></summary>
          <div>
            <label><input type="checkbox" checked={showSeals} onChange={(e) => setShowSeals(e.target.checked)} /> Show seal order</label>
            <button type="button" className="chip" onClick={toggleFullScreen}>Full screen</button>
          </div>
        </details>
      </header>

      <main>
        <section className="stage" aria-label="Camera">
          <div className="frame">
            <canvas ref={canvas} hidden={!state} />
            {!state && (
              <div className="empty">
                <p>{status === "lost" ? problem ?? "The engine is not running." : "Starting the camera"}</p>
                {status === "lost" && (
                  <p className="hint">
                    {problem ? "Trying again every few seconds." : <>Start it with <code>python scripts/run_server.py</code></>}
                  </p>
                )}
              </div>
            )}
          </div>

          <div className="corners" aria-hidden="true"><i /><i /><i /><i /></div>
          <p className={active ? "notice casting" : "notice"} role="status" hidden={!state}>{state && describe(notice, title)}</p>

          <div className="bar">
            <div className="held">
              {state?.held ? <span className="stamp" lang="ja" aria-hidden="true">{KANJI[state.held]}</span> : <Hand />}
              <p className="seal">{state?.held ?? "No seal"}</p>
            </div>
            <div className="confidence">
              <p>Confidence</p>
              <span className="percent">{seen ? percent : "--"} %</span>
              <span className="meter" aria-hidden="true"><i style={{ width: `${percent}%` }} /></span>
            </div>
            <div className="sequence">
              <p>Sequence Progress</p>
              <ol>
                {(current?.sequence ?? ["", "", ""]).map((seal, i) => (
                  <li key={i} className={current && i < doneOf(current) ? "done" : undefined}>
                    <span lang="ja" aria-hidden="true">{KANJI[seal]}</span>
                    {seal && <span className="sr">{seal}{current && i < doneOf(current) && " done"}</span>}
                  </li>
                ))}
              </ol>
            </div>
            <p className="raw">{state && (seen ? `Reading ${state.label}` : "No hands in view")}</p>
          </div>
        </section>

        <section className="rail" aria-label="Jutsu">
          <Cloud className="cloud top" />
          <h2>Jutsu</h2>
          <ul>
            {jutsus.map((j) => {
              const missing = state && j.sequence.find((s) => !state.seals.includes(s));
              return (
                <li key={j.id} className={doneOf(j) ? "jutsu started" : "jutsu"}>
                  <JutsuIcon id={j.id} />
                  <div>
                    <h3>{j.name}</h3>
                    {showSeals && <p className="recipe">{j.sequence.join(", ")}</p>}
                    {missing && <p className="untrained">Needs a model trained on the {missing} seal</p>}
                  </div>
                  <button type="button" disabled={!state || active !== null} onClick={() => preview(j.id)}
                    aria-label={`Preview ${j.name}`}>Preview</button>
                </li>
              );
            })}
          </ul>
          <Cloud className="cloud bottom" />
        </section>
      </main>
    </div>
  );
}
