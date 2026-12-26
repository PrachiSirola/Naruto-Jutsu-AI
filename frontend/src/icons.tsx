import type { ReactNode } from "react";

/** Original line and shape icons, drawn for this project. Decorative: the text next to them carries the meaning. */
function Icon({ children, box = "0 0 24 24", className = "icon" }: { children: ReactNode; box?: string; className?: string }) {
  return (
    <svg className={className} viewBox={box} fill="none" stroke="currentColor" strokeWidth="2"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{children}</svg>
  );
}

export const Hand = () => (
  <Icon>
    <path d="M18 11V6a2 2 0 0 0-4 0M14 10V4a2 2 0 0 0-4 0v2M10 10.5V6a2 2 0 0 0-4 0v8" />
    <path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-6-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15" />
  </Icon>
);

export const Speaker = ({ on }: { on: boolean }) => (
  <Icon>
    <path d="M3 9v6h4l5 4V5L7 9z" />
    <path d={on ? "M16 9a4 4 0 0 1 0 6M18.5 6a8 8 0 0 1 0 12" : "M16 9.5l5 5M21 9.5l-5 5"} />
  </Icon>
);

export const Gear = () => (
  <Icon>
    <circle cx="12" cy="12" r="5.5" strokeWidth="4" />
    <circle cx="12" cy="12" r="9" strokeWidth="3.5" strokeLinecap="butt" strokeDasharray="3.534" />
  </Icon>
);

export const Cloud = ({ className }: { className: string }) => (
  <Icon className={className} box="0 0 240 110">
    <g strokeWidth="5">
      <path d="M4 84c22 2 30-6 38-14 4-16 24-22 38-12 2-22 22-36 44-34 18-24 58-22 70 6 18-4 34 4 42 16" />
      <path d="M80 58c12 6 12 24-2 26-10 1-16-10-8-16M124 24c-14 14-6 40 16 40 20 0 24-28 6-30-12-1-16 14-6 18M194 30c10 14 4 34-12 38" />
      <path d="M40 98c30 4 50-2 66-10M236 72c-20-8-38 8-32 24 4 10 20 10 22 0" />
    </g>
  </Icon>
);

const JUTSU_ICONS: Record<string, ReactNode> = {
  ember_burst: <><path fill="#f0491d" d="M12 1c1 5 8 8 8 14a8 8 0 0 1-16 0c0-4 2-6 3-9 1 1 2 2 2 4 2-2 3-5 3-9z" /><path fill="#ffc02e" d="M12 11c1 3 4 4 4 7a4 4 0 0 1-8 0c0-2 1-3 2-4l1 1z" /></>,
  stone_rampart: <><path fill="#d98b3f" d="M7 5l5-3 5 3 1 6-6 3-6-3z" /><path fill="#b96c2a" d="M1 15l4-4 6 3 1 6-5 2-5-2z" /><path fill="#e8a45a" d="M12 20l1-6 6-3 4 4-1 5-5 2z" /></>,
  storm_fang: <><path fill="#2f9bef" d="M15 1L4 14h6L7 23 20 9h-7z" /><path fill="#ffd23c" d="M15 1L4 14h6l3-5z" /></>,
  shadow_clone: <g fill="#9147e6"><circle cx="12" cy="8" r="6" /><circle cx="6.5" cy="14.5" r="5.5" /><circle cx="17.5" cy="14.5" r="5.5" /><circle cx="12" cy="17" r="5" fill="#a765f2" /></g>,
};

export const JutsuIcon = ({ id }: { id: string }) => (
  <svg className="jutsu-icon" viewBox="0 0 24 24" aria-hidden="true">{JUTSU_ICONS[id]}</svg>
);
