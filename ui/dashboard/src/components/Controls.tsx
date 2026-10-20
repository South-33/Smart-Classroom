import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

export function Switch({
  checked,
  onChange,
  disabled,
  label,
  ariaLabel,
  title,
}: {
  checked: boolean;
  onChange: (value: boolean) => void;
  disabled?: boolean;
  label?: string;
  ariaLabel?: string;
  title?: string;
}) {
  return (
    <label className="switch" title={title}>
      {label && <span>{label}</span>}
      <input
        type="checkbox"
        role="switch"
        checked={checked}
        aria-label={ariaLabel ?? label}
        onChange={(event) => onChange(event.target.checked)}
        disabled={disabled}
      />
      <i />
    </label>
  );
}

export interface PickerOption<T extends string | number> {
  value: T;
  label: string;
}

export function Picker<T extends string | number>({
  value,
  options,
  onChange,
  disabled = false,
  className = "",
  ariaLabel,
}: {
  value: T;
  options: Array<PickerOption<T>>;
  onChange: (value: T) => void;
  disabled?: boolean;
  className?: string;
  ariaLabel?: string;
}) {
  const trigger = useRef<HTMLButtonElement>(null);
  const popover = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [position, setPosition] = useState({ left: -10000, top: -10000, minWidth: 168 });
  const selected = options.find((option) => String(option.value) === String(value));

  const place = () => {
    const button = trigger.current;
    const menu = popover.current;
    if (!button || !menu) return;
    const rect = button.getBoundingClientRect();
    const width = Math.max(rect.width, 168);
    const height = menu.offsetHeight;
    const left = Math.max(8, Math.min(rect.left, window.innerWidth - width - 8));
    const below = rect.bottom + 6;
    const top = below + height > window.innerHeight - 8
      ? Math.max(8, rect.top - height - 6)
      : below;
    setPosition({ left, top, minWidth: width });
  };

  useLayoutEffect(() => {
    if (!open) return;
    place();
    const frame = window.requestAnimationFrame(() => {
      const menu = popover.current;
      const preferred = menu?.querySelector<HTMLButtonElement>('.opt[aria-selected="true"]')
        ?? menu?.querySelector<HTMLButtonElement>(".opt");
      preferred?.focus({ preventScroll: true });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [open, options.length]);

  useEffect(() => {
    if (!open) return;
    const closeOutside = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (target && (trigger.current?.contains(target) || popover.current?.contains(target))) return;
      setOpen(false);
    };
    const closeOnResize = () => setOpen(false);
    document.addEventListener("pointerdown", closeOutside);
    window.addEventListener("resize", closeOnResize);
    return () => {
      document.removeEventListener("pointerdown", closeOutside);
      window.removeEventListener("resize", closeOnResize);
    };
  }, [open]);

  useEffect(() => {
    if (disabled) setOpen(false);
  }, [disabled]);

  const focusOption = (direction: 1 | -1 | "home" | "end") => {
    const items = [...(popover.current?.querySelectorAll<HTMLButtonElement>(".opt") ?? [])];
    if (!items.length) return;
    const index = items.indexOf(document.activeElement as HTMLButtonElement);
    if (direction === "home") items[0].focus();
    else if (direction === "end") items[items.length - 1].focus();
    else items[(index + direction + items.length) % items.length].focus();
  };

  const menu = (
    <div
      ref={popover}
      className={`popover ${open ? "is-open" : ""}`}
      role="listbox"
      aria-label={ariaLabel}
      aria-hidden={!open}
      style={position}
      onKeyDown={(event) => {
        if (event.key === "Escape") {
          event.preventDefault();
          setOpen(false);
          trigger.current?.focus();
        } else if (event.key === "ArrowDown") {
          event.preventDefault();
          focusOption(1);
        } else if (event.key === "ArrowUp") {
          event.preventDefault();
          focusOption(-1);
        } else if (event.key === "Home") {
          event.preventDefault();
          focusOption("home");
        } else if (event.key === "End") {
          event.preventDefault();
          focusOption("end");
        } else if (event.key === "Tab") {
          setOpen(false);
        }
      }}
    >
      {options.map((option) => {
        const active = String(option.value) === String(value);
        return (
          <button
            className="opt"
            type="button"
            role="option"
            aria-selected={active}
            tabIndex={open ? 0 : -1}
            key={String(option.value)}
            onClick={() => {
              onChange(option.value);
              setOpen(false);
              trigger.current?.focus();
            }}
          >
            <span>{option.label}</span>
            <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="m3 8 3 3 7-7" fill="none" stroke="currentColor" strokeWidth="1.6" /></svg>
          </button>
        );
      })}
    </div>
  );

  return (
    <>
      <button
        ref={trigger}
        className={`pick ${className}`.trim()}
        type="button"
        disabled={disabled}
        aria-label={ariaLabel}
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
        onKeyDown={(event) => {
          if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
          event.preventDefault();
          setOpen(true);
        }}
      >
        <span>{selected?.label ?? String(value)}</span>
        <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="m4 6 4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.4" /></svg>
      </button>
      {createPortal(menu, document.body)}
    </>
  );
}

export function Segmented<T extends string>({
  value,
  options,
  onChange,
}: {
  value: T;
  options: Array<{ value: T; label: string }>;
  onChange: (value: T) => void;
}) {
  return (
    <div className="seg" role="group">
      {options.map((option) => (
        <button
          type="button"
          key={option.value}
          aria-pressed={value === option.value}
          onClick={() => onChange(option.value)}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}
