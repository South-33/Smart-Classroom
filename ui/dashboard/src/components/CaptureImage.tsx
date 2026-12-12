import { useEffect, useState } from "react";
import { getFaceGalleryCaptureImage } from "../api";

export function CaptureImage({ id, onReady, className = "candidate-face" }: {
  id: string;
  onReady?: () => void;
  className?: string;
}) {
  const [result, setResult] = useState<{ id: string; src: string }>();
  useEffect(() => {
    let active = true;
    const finish = (src: string) => { if (active) setResult({ id, src }); };
    void getFaceGalleryCaptureImage(id).then(finish, () => finish(""));
    return () => { active = false; };
  }, [id]);

  const src = result?.id === id ? result.src : undefined;
  return src ? (
    <img className={className} alt="Captured face" src={src}
      onLoad={onReady} onError={() => setResult({ id, src: "" })} />
  ) : (
    <span className={className + " unavailable"}>{src === undefined ? "Loading…" : "Unavailable"}</span>
  );
}
