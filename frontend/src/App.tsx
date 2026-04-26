import { useState, useRef } from "react"

const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000"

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
            className="flex flex-col items-center gap-3 w-full"
            onDrop={onDrop}
            onDragOver={(e) => e.preventDefault()}
        >
            <p className="text-sm font-medium text-gray-500 uppercase tracking-widest">{label}</p>
            <div
                onClick={() => inputRef.current?.click()}
                className={[
                    "w-full aspect-[3/4] rounded-2xl border-2 border-dashed cursor-pointer",
                    "flex flex-col items-center justify-center overflow-hidden transition-colors",
                    preview
                        ? "border-transparent"
                        : "border-gray-300 hover:border-indigo-400 bg-gray-50 hover:bg-indigo-50",
                ].join(" ")}
            >
                {preview ? (
                    <img src={preview} alt={label} className="w-full h-full object-cover rounded-2xl" />
                ) : (
                    <div className="flex flex-col items-center gap-2 text-gray-400 px-4 text-center">
                        <svg className="w-10 h-10" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5}
                                d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
                        </svg>
                        <span className="text-sm">Click or drag & drop</span>
                    </div>
                )}
            </div>
            {file && (
                <p className="text-xs text-gray-400 truncate max-w-full px-2">{file.name}</p>
            )}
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

export default function App() {
    const [personFile, setPersonFile] = useState<File | null>(null)
    const [clothFile, setClothFile] = useState<File | null>(null)
    const [personPreview, setPersonPreview] = useState<string | null>(null)
    const [clothPreview, setClothPreview] = useState<string | null>(null)
    const [result, setResult] = useState<string | null>(null)
    const [loading, setLoading] = useState(false)
    const [error, setError] = useState<string | null>(null)

    const setImage = (
        setter: (f: File) => void,
        previewSetter: (url: string) => void,
    ) => (file: File) => {
        setter(file)
        previewSetter(URL.createObjectURL(file))
        setResult(null)
        setError(null)
    }

    const handleSubmit = async () => {
        if (!personFile || !clothFile) return
        setLoading(true)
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
        } catch (e: unknown) {
            setError(e instanceof Error ? e.message : "Request failed")
        } finally {
            setLoading(false)
        }
    }

    const canSubmit = !!personFile && !!clothFile && !loading

    return (
        <div className="min-h-screen bg-gray-50 flex flex-col items-center py-10 px-4">
            <header className="mb-10 text-center">
                <h1 className="text-3xl font-bold text-gray-900 tracking-tight">Fashion Fit</h1>
                <p className="text-gray-500 mt-1 text-sm">Virtual try-on powered by AI</p>
            </header>

            <main className="w-full max-w-3xl flex flex-col gap-8">
                {/* Upload row */}
                <div className="grid grid-cols-2 gap-6">
                    <UploadZone
                        label="Your photo"
                        file={personFile}
                        preview={personPreview}
                        onSelect={setImage(setPersonFile, setPersonPreview)}
                    />
                    <UploadZone
                        label="Clothing item"
                        file={clothFile}
                        preview={clothPreview}
                        onSelect={setImage(setClothFile, setClothPreview)}
                    />
                </div>

                {/* Submit */}
                <button
                    onClick={handleSubmit}
                    disabled={!canSubmit}
                    className={[
                        "w-full py-3 rounded-xl font-semibold text-white text-sm tracking-wide transition-all",
                        canSubmit
                            ? "bg-indigo-600 hover:bg-indigo-700 active:scale-[.98] shadow-md"
                            : "bg-gray-300 cursor-not-allowed",
                    ].join(" ")}
                >
                    {loading ? "Generating…" : "Try it on"}
                </button>

                {/* Loading */}
                {loading && (
                    <div className="flex flex-col items-center gap-3 py-6">
                        <div className="w-10 h-10 border-4 border-indigo-200 border-t-indigo-600 rounded-full animate-spin" />
                        <p className="text-sm text-gray-500">Running inference…</p>
                    </div>
                )}

                {/* Error */}
                {error && (
                    <div className="rounded-xl bg-red-50 border border-red-200 px-4 py-3 text-sm text-red-600">
                        {error}
                    </div>
                )}

                {/* Result */}
                {result && (
                    <div className="flex flex-col items-center gap-4">
                        <p className="text-sm font-medium text-gray-500 uppercase tracking-widest">Result</p>
                        <img
                            src={result}
                            alt="Try-on result"
                            className="w-full max-w-xs rounded-2xl shadow-lg"
                        />
                        <a
                            href={result}
                            download="fashion-fit-result.jpg"
                            className="text-xs text-indigo-500 hover:underline"
                        >
                            Download image
                        </a>
                    </div>
                )}
            </main>
        </div>
    )
}
