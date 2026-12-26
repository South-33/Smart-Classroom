import { useEffect, useState } from "react";
import { getFaceGalleryCaptureImage } from "../api";

export function CaptureImage({ id, onAvailability, className = "candidate-face" }: {
  id: string;
  onAvailability?: (id: string, visible: boolean) => void;
  className?: string;
}) {
  const [result, setResult] = useState<{ id: string; src: string }>();
  useEffect(() => {
    let active = true;
    const finish = (src: string) => { if (active) setResult({ id, src }); };
    void getFaceGalleryCaptureImage(id).then(finish, () => finish(""));
    return () => {
      active = false;
      onAvailability?.(id, false);
    };
  }, [id, onAvailability]);

  const src = result?.id === id ? result.src : undefined;
  return src ? (
    <img className={className} alt="Captured face" src={src}
      onLoad={() => onAvailability?.(id, true)}
      onError={() => {
        onAvailability?.(id, false);
        setResult({ id, src: "" });
      }} />
  ) : (
    <span className={className + " unavailable"} aria-busy={src === undefined}>{src === "" && "Unavailable"}</span>
  );
}
