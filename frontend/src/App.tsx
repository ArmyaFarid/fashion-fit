import { useState, useRef } from "react"
import { DatasetTryOnPage } from "./pages/DatasetTryOnPage"
import { RightPanel, type PanelState } from "./components/TryOnPanel"

const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000"

type Page = "upload" | "dataset"

// ---------------------------------------------------------------------------
// Upload zone
// ---------------------------------------------------------------------------

interface UploadZoneProps {
    label: string
    file: File | null
    preview: string | null
    onSelect: (file: File) => void
}

const UploadZone: React.FC<UploadZoneProps> = ({ label, file, preview, onSelect }) => {
    const inputRef = useRef<HTMLInputElement>(null)

    const handleFile = (f: File) => {
        if (f.type.startsWith("image/")) onSelect(f)
    }

    const onDrop = (e: React.DragEvent) => {
        e.preventDefault()
        const f = e.dataTransfer.files[0]
        if (f) handleFile(f)
    }

    return (
        <div
            className="flex flex-col gap-2 w-full"
            onDrop={onDrop}
            onDragOver={(e) => e.preventDefault()}
        >
            <p className="text-xs font-semibold text-gray-400 uppercase tracking-widest">{label}</p>
            <div
                onClick={() => inputRef.current?.click()}
                className={[
                    "w-full h-36 rounded-xl border-2 border-dashed cursor-pointer",
                    "flex flex-col items-center justify-center overflow-hidden transition-colors",
                    preview
                        ? "border-transparent"
                        : "border-gray-200 hover:border-indigo-400 bg-gray-50 hover:bg-indigo-50",
                ].join(" ")}
            >
                {preview ? (
                    <img src={preview} alt={label} className="w-full h-full object-cover object-top" />
                ) : (
                    <div className="flex flex-col items-center gap-2 text-gray-300 px-4 text-center">
                        <svg className="w-8 h-8" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5}
                                d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
                        </svg>
                        <span className="text-xs">Click or drag & drop</span>
                    </div>
                )}
            </div>
            {file ? (
                <p className="text-[11px] text-gray-400 truncate max-w-full">{file.name}</p>
            ) : null}
            <input
                ref={inputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                    const f = e.target.files?.[0]
                    if (f) handleFile(f)
                }}
            />
        </div>
    )
}

// ---------------------------------------------------------------------------
// Upload page
// ---------------------------------------------------------------------------

function UploadPage() {
    const [personFile, setPersonFile]       = useState<File | null>(null)
    const [clothFile, setClothFile]         = useState<File | null>(null)
    const [personPreview, setPersonPreview] = useState<string | null>(null)
    const [clothPreview, setClothPreview]   = useState<string | null>(null)
    const [result, setResult]               = useState<string | null>(null)
    const [panelState, setPanelState]       = useState<PanelState>("empty")
    const [error, setError]                 = useState<string | null>(null)

    const handlePersonSelect = (file: File) => {
        setPersonFile(file)
        const url = URL.createObjectURL(file)
        setPersonPreview(url)
        setResult(null)
        setError(null)
        setPanelState("person")
    }

    const handleClothSelect = (file: File) => {
        setClothFile(file)
        setClothPreview(URL.createObjectURL(file))
        setResult(null)
        setError(null)
    }

    const handleSubmit = async () => {
        if (!personFile || !clothFile) return
        setPanelState("loading")
        setError(null)
        setResult(null)

        try {
            const body = new FormData()
            body.append("person_image", personFile)
            body.append("cloth_image", clothFile)

            const res = await fetch(`${API_URL}/try-on`, { method: "POST", body })

            if (!res.ok) {
                const detail = await res.json().catch(() => ({ detail: res.statusText }))
                throw new Error(detail?.detail ?? "Unknown error")
            }

            const blob = await res.blob()
            setResult(URL.createObjectURL(blob))
            setPanelState("result")
        } catch (e: unknown) {
            setError(e instanceof Error ? e.message : "Request failed")
            setPanelState(personPreview ? "person" : "empty")
        }
    }

    const canSubmit = !!personFile && !!clothFile && panelState !== "loading"

    return (
        <div className="w-full flex flex-col gap-5">
            {/* Joke warning banner */}
            <div className="rounded-2xl border border-yellow-200 bg-yellow-50 px-5 py-4 flex gap-3 items-start text-sm">
                <span className="text-2xl leading-none">🤡</span>
                <div>
                    <p className="font-semibold text-yellow-800">Brave soul detected.</p>
                    <p className="text-yellow-700 mt-0.5">
                        Uploading your own photo is technically supported, but the results are…
                        let's call them <em>avant-garde</em>. 🎨 Our model was trained on dataset
                        images, so expect a surprise masterpiece rather than a fashion shoot.
                        You have been warned. 😅
                    </p>
                </div>
            </div>

            <div className="w-full flex gap-6 items-start">
                {/* Left: upload zones + button */}
                <div className="w-2/5 flex flex-col gap-5 flex-shrink-0">
                    <div className="grid grid-cols-2 gap-3">
                        <UploadZone
                            label="Your photo"
                            file={personFile}
                            preview={personPreview}
                            onSelect={handlePersonSelect}
                        />
                        <UploadZone
                            label="Clothing item"
                            file={clothFile}
                            preview={clothPreview}
                            onSelect={handleClothSelect}
                        />
                    </div>

                    <button
                        onClick={handleSubmit}
                        disabled={!canSubmit}
                        className={[
                            "w-full py-2.5 rounded-xl font-semibold text-white text-sm tracking-wide transition-all",
                            canSubmit
                                ? "bg-indigo-600 hover:bg-indigo-700 active:scale-[.98] shadow-md"
                                : "bg-gray-200 text-gray-400 cursor-not-allowed",
                        ].join(" ")}
                    >
                        {panelState === "loading" ? "Generating…" : "Try it on"}
                    </button>

                    {error ? (
                        <div className="rounded-xl bg-red-50 border border-red-200 px-3 py-2 text-xs text-red-600">
                            {error}
                        </div>
                    ) : null}
                </div>

                {/* Right: portrait panel */}
                <div className="flex-1 min-w-0">
                    <RightPanel
                        personUrl={personPreview}
                        result={result}
                        state={panelState}
                        emptyLabel="Upload your photo to preview"
                    />
                    {panelState === "loading" ? (
                        <p className="text-center text-xs text-gray-400 mt-2">Running inference…</p>
                    ) : null}
                </div>
            </div>
        </div>
    )
}

// ---------------------------------------------------------------------------
// Tab bar
// ---------------------------------------------------------------------------

interface TabBarProps {
    page: Page
    onSelect: (p: Page) => void
}

const TabBar: React.FC<TabBarProps> = ({ page, onSelect }) => (
    <div className="flex gap-1 bg-gray-100 rounded-xl p-1 mt-3">
        {([
            ["dataset", "Browse Dataset"],
            ["upload",  "Upload Photo"],
        ] as [Page, string][]).map(([id, label]) => (
            <button
                key={id}
                onClick={() => onSelect(id)}
                className={[
                    "flex-1 py-2 px-4 rounded-lg text-sm font-medium transition-all",
                    page === id
                        ? "bg-white text-indigo-700 shadow-sm"
                        : "text-gray-500 hover:text-gray-700",
                ].join(" ")}
            >
                {label}
            </button>
        ))}
    </div>
)

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

export default function App() {
    const [page, setPage] = useState<Page>("dataset")

    return (
        <div className="min-h-screen bg-gray-50 flex flex-col items-center py-5 px-4">
            <header className="mb-4 text-center w-full max-w-3xl">
                {/* <h2 className="text-xl font-bold text-gray-900 tracking-tight">Fashion Fit</h2> */}
                <p className="text-gray-400 text-xs">Fashion Fit : a Virtual try-on powered by Armya</p>
                <TabBar page={page} onSelect={setPage} />
            </header>

            <main className="w-full max-w-3xl flex flex-col gap-4">
                {page === "upload" ? <UploadPage /> : <DatasetTryOnPage />}
            </main>
        </div>
    )
}
