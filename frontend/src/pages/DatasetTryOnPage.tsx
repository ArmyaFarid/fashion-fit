import { useState, useEffect } from "react"
import { RightPanel, type PanelState } from "../components/TryOnPanel"

const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000"

interface DatasetImage {
    id: string
    url: string
}

// ---------------------------------------------------------------------------
// Compact image grid
// ---------------------------------------------------------------------------

interface ImageGridProps {
    label: string
    images: DatasetImage[]
    selected: string | null
    onSelect: (id: string) => void
}

const ImageGrid: React.FC<ImageGridProps> = ({ label, images, selected, onSelect }) => (
    <div className="flex flex-col gap-2">
        <p className="text-xs font-semibold text-gray-400 uppercase tracking-widest">{label}</p>
        {images.length === 0 ? (
            <p className="text-xs text-gray-400 py-4 text-center">
                No images — add files to <code className="bg-gray-100 px-1 rounded">data/{label.toLowerCase()}/</code>
            </p>
        ) : (
            <div className="grid grid-cols-3 gap-1.5 max-h-40 overflow-y-auto pr-0.5">
                {images.map((img) => (
                    <button
                        key={img.id}
                        onClick={() => onSelect(img.id)}
                        className={[
                            "relative aspect-[3/4] rounded-lg overflow-hidden border-2 transition-all",
                            selected === img.id
                                ? "border-indigo-500 ring-2 ring-indigo-200 scale-[1.03]"
                                : "border-transparent hover:border-indigo-300",
                        ].join(" ")}
                    >
                        <img
                            src={`${API_URL}${img.url}`}
                            alt={img.id}
                            className="w-full h-full object-cover object-top"
                        />
                        {selected === img.id ? (
                            <div className="absolute inset-0 bg-indigo-500/10 flex items-end justify-center pb-1">
                                <span className="text-[9px] text-indigo-700 font-semibold bg-white/80 px-1 rounded">
                                    ✓
                                </span>
                            </div>
                        ) : null}
                    </button>
                ))}
            </div>
        )}
    </div>
)

// ---------------------------------------------------------------------------
// DatasetTryOnPage
// ---------------------------------------------------------------------------

export function DatasetTryOnPage() {
    const [models, setModels]               = useState<DatasetImage[]>([])
    const [clothes, setClothes]             = useState<DatasetImage[]>([])
    const [selectedModel, setSelectedModel] = useState<string | null>(null)
    const [selectedCloth, setSelectedCloth] = useState<string | null>(null)
    const [personUrl, setPersonUrl]         = useState<string | null>(null)
    const [result, setResult]               = useState<string | null>(null)
    const [panelState, setPanelState]       = useState<PanelState>("empty")
    const [fetching, setFetching]           = useState(true)
    const [error, setError]                 = useState<string | null>(null)

    useEffect(() => {
        Promise.all([
            fetch(`${API_URL}/dataset/models`).then((r) => r.json()),
            fetch(`${API_URL}/dataset/clothes`).then((r) => r.json()),
        ])
            .then(([m, c]) => {
                setModels(m)
                setClothes(c)
            })
            .catch(() => setError("Failed to load dataset images — is the API running?"))
            .finally(() => setFetching(false))
    }, [])

    const runInference = async (modelId: string, clothId: string) => {
        setPanelState("loading")
        setResult(null)
        setError(null)

        try {
            const res = await fetch(`${API_URL}/try-on/dataset`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ model_id: modelId, cloth_id: clothId }),
            })

            if (!res.ok) {
                const detail = await res.json().catch(() => ({ detail: res.statusText }))
                throw new Error(detail?.detail ?? "Unknown error")
            }

            const blob = await res.blob()
            setResult(URL.createObjectURL(blob))
            setPanelState("result")
        } catch (e: unknown) {
            setError(e instanceof Error ? e.message : "Request failed")
            setPanelState("person")
        }
    }

    const handleSelectModel = (id: string) => {
        const img = models.find((m) => m.id === id)
        setSelectedModel(id)
        setPersonUrl(img ? `${API_URL}${img.url}` : null)
        setResult(null)
        setPanelState("person")
        setError(null)

        if (selectedCloth) {
            runInference(id, selectedCloth)
        }
    }

    const handleSelectCloth = (id: string) => {
        setSelectedCloth(id)
        setResult(null)
        setError(null)

        if (selectedModel) {
            runInference(selectedModel, id)
        }
    }

    if (fetching) {
        return (
            <div className="flex items-center justify-center py-20">
                <div className="w-8 h-8 border-4 border-indigo-200 border-t-indigo-600 rounded-full animate-spin" />
            </div>
        )
    }

    return (
        <div className="w-full flex gap-6 items-start">
            {/* Left: selection grids */}
            <div className="w-2/5 flex flex-col gap-3 flex-shrink-0">
                <ImageGrid
                    label="Model"
                    images={models}
                    selected={selectedModel}
                    onSelect={handleSelectModel}
                />
                <div className="border-t border-gray-100" />
                <ImageGrid
                    label="Clothing"
                    images={clothes}
                    selected={selectedCloth}
                    onSelect={handleSelectCloth}
                />

                {(selectedModel ?? selectedCloth) ? (
                    <div className="text-[11px] text-gray-400 bg-gray-50 rounded-lg px-3 py-2 leading-5">
                        <span className="font-medium text-gray-600">{selectedModel ?? "—"}</span>
                        <span className="mx-1">×</span>
                        <span className="font-medium text-gray-600">{selectedCloth ?? "—"}</span>
                    </div>
                ) : null}

                {error ? (
                    <div className="rounded-xl bg-red-50 border border-red-200 px-3 py-2 text-xs text-red-600">
                        {error}
                    </div>
                ) : null}
            </div>

            {/* Right: portrait panel */}
            <div className="flex-1 min-w-0">
                <RightPanel personUrl={personUrl} result={result} state={panelState} />
                {panelState === "loading" ? (
                    <p className="text-center text-xs text-gray-400 mt-2">
                        First run caches preprocessing — may take a moment.
                    </p>
                ) : null}
            </div>
        </div>
    )
}
