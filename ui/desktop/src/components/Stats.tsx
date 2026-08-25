import type { ReactNode } from "react";

export function HoverStat({
  label,
  value,
  subvalue,
  tone = "normal",
  children,
}: {
  label: string;
  value: ReactNode;
  subvalue?: ReactNode;
  tone?: "normal" | "good" | "warn" | "bad";
  children?: ReactNode;
}) {
  return (
    <div className={`hover-stat tone-${tone}`} tabIndex={0}>
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {subvalue && <div className="stat-subvalue">{subvalue}</div>}
      {children && <div className="hover-detail">{children}</div>}
    </div>
  );
}

export function KeyValue({ label, value, muted }: { label: string; value: ReactNode; muted?: boolean }) {
  return (
    <div className="key-value">
      <span>{label}</span>
      <strong className={muted ? "muted-value" : ""}>{value}</strong>
    </div>
  );
}

export function StatusDot({ state }: { state: "good" | "warn" | "bad" | "idle" }) {
  return <span className={`status-dot ${state}`} aria-hidden="true" />;
}
