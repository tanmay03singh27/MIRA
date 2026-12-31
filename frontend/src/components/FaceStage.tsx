import { useEffect, useMemo, useRef, type Ref } from "react";
import type { Box, Explanation, FacePrediction } from "@/lib/api";
import { cn } from "@/lib/cn";

export function useObjectUrl(blob: Blob | null) {
  const url = useMemo(() => (blob ? URL.createObjectURL(blob) : null), [blob]);
  useEffect(() => () => void (url && URL.revokeObjectURL(url)), [url]);
  return url;
}

function Heat({ explanation }: { explanation: Explanation }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const { heatmap } = explanation;
  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    const [r, g, b] = [94, 200, 176];
    const image = context.createImageData(heatmap[0]?.length ?? 1, heatmap.length);
    heatmap.flat().forEach((v, i) => image.data.set([r, g, b, Math.round(v * 190)], i * 4));
    context.putImageData(image, 0, 0); // the browser smooths the 3x3 grid when it scales the canvas
  }, [heatmap]);
  return <canvas ref={canvas} width={heatmap[0]?.length ?? 1} height={heatmap.length} className="size-full" />;
}

const Outline = ({ box, main, scale }: { box: Box; main?: boolean; scale: number }) => (
  <rect x={box.x} y={box.y} width={box.width} height={box.height} rx={4 * scale} fill="none" stroke={main ? "#5EC8B0" : "#E8EAED"} strokeWidth={(main ? 2.5 : 1.5) * scale} strokeDasharray={main ? undefined : `${6 * scale}`} />
);

/** Photo or live video with the detected face drawn on top. */
export function FaceStage({ videoRef, photo, result, explanation, mirrored }: { videoRef?: Ref<HTMLVideoElement>; photo?: string | null; result: FacePrediction | null; explanation?: Explanation | null; mirrored?: boolean }) {
  const scale = result ? Math.max(result.image_width, result.image_height) / 480 : 1;
  const media = "block max-h-[440px] min-h-[200px] w-full object-contain";
  return (
    <div className={cn("relative overflow-hidden rounded-sm bg-raised", mirrored && "-scale-x-100")}>
      {photo ? <img src={photo} alt="The picture being analysed" className={media} /> : <video ref={videoRef} autoPlay muted playsInline aria-label="Live camera picture" className={media} />}
      {result && (
        <svg data-testid="face-box" aria-hidden viewBox={`0 0 ${result.image_width} ${result.image_height}`} className="absolute inset-0 size-full">
          {explanation && (
            <foreignObject x={explanation.crop.x} y={explanation.crop.y} width={explanation.crop.width} height={explanation.crop.height}><Heat explanation={explanation} /></foreignObject>
          )}
          {result.other_faces.map((box) => <Outline key={`${box.x}-${box.y}`} box={box} scale={scale} />)}
          <Outline box={result.face} main scale={scale} />
        </svg>
      )}
    </div>
  );
}
