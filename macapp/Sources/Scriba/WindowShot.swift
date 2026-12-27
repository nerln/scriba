import AppKit

/// Saves a PNG of the app's own window, for documentation.
///
/// `screencapture` and every other screen grabber needs the screen recording
/// permission, which is a large thing to hand out for the sake of a README. An app
/// asking for an image of its own window needs nothing: it already owns the pixels.
/// Nothing outside this window can end up in the frame, which is also the point.
///
/// Off unless SCRIBA_SHOTS names a folder, so the menu item does not exist in a
/// normal build:
///
///     SCRIBA_SHOTS=~/dev/scriba/docs/img ./Scriba.app/Contents/MacOS/Scriba
///
/// then File > Save window as PNG, or ⌥⌘P. With SCRIBA_SHOTS_LOOK=dark the window is dark
/// whatever the Mac is, and always the same size on the sharpest screen there is, so that
/// pictures taken on different days can lie one over the other.
enum WindowShot {

    static var isEnabled: Bool { directory != nil }

    static var directory: URL? {
        guard let raw = ProcessInfo.processInfo.environment["SCRIBA_SHOTS"],
              !raw.isEmpty else { return nil }
        return URL(fileURLWithPath: (raw as NSString).expandingTildeInPath)
    }

    /// Points. Twice as many pixels on a Retina screen.
    static let size = CGSize(width: 1261, height: 869)

    @MainActor static func dress() {
        guard isEnabled, ProcessInfo.processInfo.environment["SCRIBA_SHOTS_LOOK"] == "dark",
              let window = NSApp.windows.first(where: \.isVisible) else { return }
        NSApp.appearance = NSAppearance(named: .darkAqua)
        let screen = NSScreen.screens.max { $0.backingScaleFactor < $1.backingScaleFactor }
        guard let room = screen?.visibleFrame else { return }
        window.setFrame(CGRect(x: room.midX - size.width / 2, y: room.midY - size.height / 2,
                               width: size.width, height: size.height), display: true)
    }

    @discardableResult
    static func save(named name: String? = nil) -> URL? {
        guard let dir = directory,
              let front = NSApp.keyWindow ?? NSApp.windows.first(where: \.isVisible)
        else { return nil }
        // A sheet is a window of its own, and alone it says nothing of where it is.
        let window = front.sheetParent ?? front

        guard let data = png(of: window) else { return nil }

        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let url = dir.appendingPathComponent((name ?? nextName()) + ".png")
        do {
            try data.write(to: url)
            NSSound(named: "Grab")?.play()
            return url
        } catch {
            NSSound.beep()
            return nil
        }
    }

    /// For what lasts less than a hand can catch, like the word being heard: up to
    /// twenty-four pictures in the next twenty seconds, one each time something changes
    /// under the top quarter of the window, where the clock of a player runs.
    @MainActor static func burst() {
        guard let dir = directory, let front = NSApp.windows.first(where: \.isVisible) else { return }
        var kept: [CGImage] = [], last: CFData?
        let end = Date().addingTimeInterval(20)
        Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { timer in
            MainActor.assumeIsolated {
                if let now = image(of: front),
                   let bytes = now.cropping(to: CGRect(x: 0, y: now.height / 4, width: now.width,
                                                       height: now.height * 3 / 4))
                       .flatMap({ NSBitmapImageRep(cgImage: $0).tiffRepresentation as CFData? }),
                   bytes != last {
                    if last != nil { kept.append(now) }
                    last = bytes
                }
                guard kept.count >= 24 || Date() > end else { return }
                timer.invalidate()
                for (n, picture) in kept.enumerated() {
                    try? NSBitmapImageRep(cgImage: picture).representation(using: .png, properties: [:])?
                        .write(to: dir.appendingPathComponent(String(format: "burst-%02d.png", n)))
                }
            }
        }
    }

    /// PNG of one window, from inside the process that owns it.
    ///
    /// Asking the window server for the window's own image is the only version of
    /// this that comes back complete. Drawing the view hierarchy by hand
    /// (`cacheDisplay`) skips whatever the compositor is responsible for, and on a
    /// NavigationSplitView that is the entire sidebar: it came out as a white
    /// rectangle with no rows in it.
    private static func png(of window: NSWindow) -> Data? {
        image(of: window).flatMap {
            NSBitmapImageRep(cgImage: $0).representation(using: .png, properties: [:])
        }
    }

    private static func image(of window: NSWindow) -> CGImage? {
        let ids = ([window.attachedSheet, window].compactMap { $0 })
            .map { UnsafeRawPointer(bitPattern: UInt($0.windowNumber)) }
        var pointers = ids
        guard let list = CFArrayCreate(nil, &pointers, pointers.count, nil) else { return nil }
        return CGImage(windowListFromArrayScreenBounds: .null, windowArray: list,
                       imageOption: [.boundsIgnoreFraming, .bestResolution])
    }

    /// shot-01, shot-02, and so on. Overwriting the previous one silently is how
    /// you end up with a README that quietly lost a picture.
    private static func nextName() -> String {
        guard let dir = directory else { return "shot" }
        let taken = (try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []
        for n in 1...99 {
            let candidate = String(format: "shot-%02d", n)
            if !taken.contains(candidate + ".png") { return candidate }
        }
        return "shot"
    }
}
