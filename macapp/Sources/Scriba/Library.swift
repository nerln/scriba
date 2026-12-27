import AppKit
import Foundation

/// Finding recordings, and tidying the list afterwards.
///
/// Two jobs that turn out to be the same job. Somebody with a folder of voice
/// memos does not want to drag them in one at a time, and somebody who has done
/// that a few times does not want a list of two hundred rows either. So: pull in
/// a whole tree at once, and be able to take things out of the list again.
enum Library {

    // MARK: - finding

    /// Every recording under a folder, in the order somebody would read them.
    ///
    /// Depth first and sorted, so a tree of interviews comes in grouped by folder
    /// rather than in whatever order the filesystem felt like. Packages are
    /// skipped: a .app or a Logic project is a folder full of audio that nobody
    /// means to transcribe.
    static func recordings(under root: URL, limit: Int = 2_000) -> [(url: URL, collection: String)] {
        let manager = FileManager.default
        var found: [(URL, String)] = []

        guard let walker = manager.enumerator(
            at: root,
            includingPropertiesForKeys: [.isRegularFileKey, .isDirectoryKey, .isPackageKey],
            options: [.skipsHiddenFiles, .skipsPackageDescendants]
        ) else { return [] }

        for case let url as URL in walker {
            if found.count >= limit { break }
            let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .isPackageKey])
            if values?.isPackage == true {
                walker.skipDescendants()
                continue
            }
            guard values?.isRegularFile == true, isRecording(url) else { continue }
            found.append((url, collection(of: url, under: root)))
        }

        // As the Finder orders them: "Recording 2" before "Recording 10".
        return found
            .sorted { a, b in
                let folders = a.1.localizedStandardCompare(b.1)
                if folders != .orderedSame { return folders == .orderedAscending }
                return a.0.lastPathComponent
                    .localizedStandardCompare(b.0.lastPathComponent) == .orderedAscending
            }
            .map { (url: $0.0, collection: $0.1) }
    }

    /// Whether this file is something the engine can read.
    ///
    /// By extension, because that is how the engine decides (audio.py, AUDIO_EXTS).
    /// This used to ask the system for the type first, which accepts more than the
    /// engine opens: such a file joined the queue, waited its turn and failed there.
    static func isRecording(_ url: URL) -> Bool {
        knownExtensions.contains(url.pathExtension.lowercased())
    }

    /// The same list the engine keeps.
    static let knownExtensions: Set<String> = [
        "m4a", "qta", "mp3", "wav", "aiff", "aif", "aac", "flac", "ogg", "opus", "wma",
        "mp4", "mov", "m4v", "mkv", "avi", "webm",
        "caf", "amr", "3gp", "3g2", "m4b", "aifc", "mpg", "mpeg",
    ]

    /// The folder a recording sat in, relative to the one it was added from.
    ///
    /// Files directly inside the chosen folder have no collection: they are
    /// already grouped by having been chosen. Deeper ones carry the path, so
    /// "Interviews/March" stays distinct from "Interviews/April".
    static func collection(of url: URL, under root: URL) -> String {
        let rootParts = root.standardizedFileURL.pathComponents
        let parts = url.standardizedFileURL.deletingLastPathComponent().pathComponents
        guard parts.count > rootParts.count,
              Array(parts.prefix(rootParts.count)) == rootParts else { return "" }
        return parts.dropFirst(rootParts.count).joined(separator: "/")
    }
}

/// The documents the engine writes for a recording (export.py, FILENAMES).
enum Documents {
    static let suffix = " (source).md"

    static func main(in outputs: [String]) -> String? {
        outputs.first { $0.hasSuffix(suffix) }
    }

    /// Straight from the folder, for a row whose job has not been read.
    static func main(ofJob jobDir: String) -> String? {
        let folder = jobDir + "/output"
        let names = (try? FileManager.default.contentsOfDirectory(atPath: folder)) ?? []
        return main(in: names.sorted().map { folder + "/" + $0 })
    }

    /// Opens a document to be read. Returns what to tell the person when it did not.
    ///
    /// In TextEdit when nothing on this Mac opens Markdown: the system's own answer to
    /// that is a dialog about choosing an application.
    @MainActor
    static func open(_ path: String) -> String? {
        let url = URL(fileURLWithPath: path)
        guard FileManager.default.fileExists(atPath: path) else {
            return "The document is no longer in its folder. Saving the names writes it again."
        }
        let workspace = NSWorkspace.shared
        if workspace.urlForApplication(toOpen: url) != nil, workspace.open(url) { return nil }
        guard let editor = workspace.urlForApplication(withBundleIdentifier: "com.apple.TextEdit") else {
            return "No application on this Mac opens this document. Use Show in Finder."
        }
        workspace.open([url], withApplicationAt: editor, configuration: NSWorkspace.OpenConfiguration())
        return nil
    }

    /// Whether somebody corrected a document after it was written. The engine writes
    /// all the formats in one go, so one that is newer than the others was changed by
    /// a person, and writing them again would lose that without a word.
    static func changedByHand(_ document: String?) -> Bool {
        guard let document, document.hasSuffix(suffix) else { return false }
        let stem = String(document.dropLast(suffix.count))
        let all = [document] + [".md", ".txt", ".srt", ".vtt", ".json"].map { stem + $0 }
        let dates = all.compactMap { path -> Date? in
            let attributes = try? FileManager.default.attributesOfItem(atPath: path)
            return attributes?[.modificationDate] as? Date
        }
        guard let first = dates.min(), let last = dates.max() else { return false }
        return last.timeIntervalSince(first) > 5
    }
}
