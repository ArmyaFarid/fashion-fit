import { useRef } from "react"

export type PanelState = "empty" | "person" | "loading" | "result"

// ---------------------------------------------------------------------------
// Magic overlay
// ---------------------------------------------------------------------------

const SPARKLES = ["✨", "⭐", "💫", "🌟", "✦", "✧"]

export const MagicOverlay: React.FC = () => {
    const sparks = useRef(
        Array.from({ length: 7 }, (_, i) => ({
            emoji: SPARKLES[i % SPARKLES.length],
            top:   `${10 + Math.round(Math.random() * 75)}%`,
            left:  `${5  + Math.round(Math.random() * 88)}%`,
            delay: `${(i * 0.31).toFixed(2)}s`,
            size:  14 + (i % 3) * 6,
        }))
    )

    return (
        <div className="absolute inset-0 rounded-2xl overflow-hidden flex items-center justify-center">
            <div className="absolute inset-0 overflow-hidden rounded-2xl">
                <div
                    className="absolute inset-y-0 w-1/3 anim-shimmer"
                    style={{
                        background: "linear-gradient(105deg, transparent 30%, rgba(255,255,255,0.55) 50%, transparent 70%)",
                    }}
                />
            </div>
            <div className="absolute inset-0 bg-indigo-900/30 rounded-2xl" />
            {sparks.current.map((s, i) => (
                <span
                    key={i}
                    className="absolute anim-float select-none pointer-events-none"
                    style={{ top: s.top, left: s.left, fontSize: s.size, animationDelay: s.delay }}
                >
                    {s.emoji}
                </span>
            ))}
            <div className="relative z-10 flex flex-col items-center gap-2">
                <span className="text-4xl anim-float" style={{ animationDelay: "0.1s" }}>🪄</span>
                <p className="text-white text-xs font-semibold bg-black/40 px-3 py-1 rounded-full backdrop-blur-sm">
                    Generating…
                </p>
            </div>
        </div>
    )
}

// ---------------------------------------------------------------------------
// Right panel
// ---------------------------------------------------------------------------

interface RightPanelProps {
    personUrl: string | null
    result: string | null
    state: PanelState
    emptyLabel?: string
}

export const RightPanel: React.FC<RightPanelProps> = ({
    personUrl,
    result,
    state,
    emptyLabel = "Select a model to preview",
}) => {
    if (state === "empty") {
        return (
            <div className="w-full h-full min-h-[280px] max-h-[420px] rounded-2xl border-2 border-dashed border-gray-200 flex flex-col items-center justify-center gap-3 text-gray-300">
                <span className="text-5xl">👗</span>
                <p className="text-sm">{emptyLabel}</p>
            </div>
        )
    }

    return (
        <div className="relative w-full rounded-2xl overflow-hidden shadow-lg" style={{ aspectRatio: "3/4", maxHeight: "420px" }}>
            {personUrl ? (
                <img
                    src={personUrl}
                    alt="Preview"
                    className="absolute inset-0 w-full h-full object-cover"
                />
            ) : null}

            {state === "loading" ? <MagicOverlay /> : null}

            {state === "result" && result ? (
                <img
                    src={result}
                    alt="Try-on result"
                    className="absolute inset-0 w-full h-full object-cover anim-fade-scale"
                />
            ) : null}

            {state === "result" && result ? (
                <a
                    href={result}
                    download="fashion-fit-result.jpg"
                    className="absolute bottom-3 right-3 text-[11px] text-white bg-black/50 hover:bg-black/70 px-3 py-1.5 rounded-full backdrop-blur-sm transition-colors"
                >
                    Download ↓
                </a>
            ) : null}
        </div>
    )
}
