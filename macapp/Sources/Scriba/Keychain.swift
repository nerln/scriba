import Foundation
import Security

/// The Hugging Face token in the Keychain, from when separating the voices took one.
///
/// Settings had a field for it until the model came with scriba. What is left is to say
/// that one is there and to take it away. Saving one is for a model of somebody's own
/// choice, which only a terminal can give, and `scriba token` does that.
///
/// The item belongs to `/usr/bin/security`, which made it for `scriba token` and for the
/// old field alike, so removing it goes through that tool: from this application, whose
/// signature changes with every build, the Keychain would ask for its password.
enum Keychain {
    static let service = "scriba-hf-token"

    static let securityTool = "/usr/bin/security"

    /// The service name is a parameter so the tests can use a throwaway one: nothing
    /// automated should reach the real entry.
    private static func query(_ service: String) -> [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: service]
    }

    /// Whether a token is there. Deliberately does not return it: nothing in this
    /// application needs to see the value, only whether one has been set. Asking
    /// for no data and no attributes is asking for nothing the item guards, so
    /// this never raises a dialog, whoever made the item.
    static func hasToken(service: String = service) -> Bool {
        var q = query(service)
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        return SecItemCopyMatching(q as CFDictionary, nil) == errSecSuccess
    }

    // MARK: - what is told to `security`

    /// One argument as `security -i` reads it: in double quotes, with a quote or
    /// a backslash inside escaped. Nil when it holds a line break or another
    /// control character, which would end the command or be read as something
    /// else.
    static func quoted(_ text: String) -> String? {
        var out = "\""
        for scalar in text.unicodeScalars {
            if scalar.value < 0x20 || scalar.value == 0x7f { return nil }
            if scalar == "\"" || scalar == "\\" { out += "\\" }
            out.unicodeScalars.append(scalar)
        }
        return out + "\""
    }

    /// The line that removes one item stored under `service`.
    static func deleteCommand(service: String) -> String? {
        guard let s = quoted(service) else { return nil }
        return "delete-generic-password -s \(s)\n"
    }

    // MARK: - running it

    /// What a child process did.
    struct Ran: Equatable {
        var status: Int32
        /// Standard output and standard error together.
        var output: String
        /// It was still running at the limit and was ended.
        var timedOut: Bool
    }

    /// Run `tool`, write `input` on its standard input, and wait for it. Nil when
    /// it could not be started at all.
    ///
    /// Blocks, so it is called off the main thread. It waits for a limit rather
    /// than for ever because the Keychain may put a question to the person, and
    /// a question nobody answers must not keep a button spinning.
    static func run(tool: String = securityTool, arguments: [String] = ["-i"],
                    input: String, limit: TimeInterval = 60) -> Ran? {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: tool)
        process.arguments = arguments
        let stdin = Pipe()
        let out = Pipe()
        process.standardInput = stdin
        process.standardOutput = out
        process.standardError = out
        let done = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in done.signal() }
        do { try process.run() } catch { return nil }

        // A tool that has already gone must not take this application down with
        // it: writing to a pipe nobody reads raises SIGPIPE, which ends the
        // process. Ask for the error instead, on this one descriptor.
        _ = fcntl(stdin.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
        try? stdin.fileHandleForWriting.write(contentsOf: Data(input.utf8))
        try? stdin.fileHandleForWriting.close()

        var timedOut = false
        if done.wait(timeout: .now() + limit) == .timedOut {
            timedOut = true
            process.terminate()
            _ = done.wait(timeout: .now() + 5)
        }
        let data = out.fileHandleForReading.readDataToEndOfFile()
        return Ran(status: process.terminationStatus,
                   output: String(decoding: data, as: UTF8.self), timedOut: timedOut)
    }

    /// The first thing `security` said that is not bookkeeping.
    static func reason(in output: String) -> String? {
        for raw in output.split(whereSeparator: \.isNewline) {
            let line = raw.trimmingCharacters(in: .whitespaces)
            // "delete-generic-password: returned 45" is the tool counting, not saying.
            if line.isEmpty || line.range(of: #": returned \d+$"#, options: .regularExpression) != nil {
                continue
            }
            return line
        }
        return nil
    }

    // MARK: - removing

    /// `work` on a thread of its own, for the caller to await. Removing waits for a
    /// child process, and for a person if the Keychain asks one a question, which is
    /// not something to do on the main thread or to park on the pool Swift's tasks
    /// share.
    static func inBackground<T>(_ work: @escaping @Sendable () -> T) async -> T {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async { continuation.resume(returning: work()) }
        }
    }

    /// Whether the tool's words say that it may not change this item.
    private static func blockedByAnotherProgram(_ output: String) -> Bool {
        let text = output.lowercased()
        return ["not allowed", "denied", "cancel", "authoriz"].contains { text.contains($0) }
    }

    /// Remove the token, and say what the Keychain did. Nil when no token is
    /// left, a sentence when one is. The answer is whether the item is still
    /// there, not the status of the delete: the status was ignored, and the
    /// panel announced that the token was gone while the engine went on using it.
    /// Blocks while `security` runs: call it off the main thread.
    @discardableResult
    static func forget(service: String = service) -> String? {
        guard hasToken(service: service) else { return nil }
        guard let command = deleteCommand(service: service) else {
            return removalProblem(nil, service: service)
        }
        var last: Ran?
        // One delete takes one item. A second item under the same service, from
        // another account, would go on answering the engine, so go on while the
        // tool says it removed one and one is still there.
        for _ in 0..<4 {
            last = run(input: command)
            guard let ran = last, !ran.timedOut, ran.status == 0, hasToken(service: service)
            else { break }
        }
        guard hasToken(service: service) else { return nil }
        return removalProblem(last, service: service)
    }

    /// What to tell somebody whose token is still in the Keychain after a delete.
    static func removalProblem(_ ran: Ran?, service: String = service) -> String {
        let terminal = "security delete-generic-password -s \(service)"
        guard let ran else {
            return "Scriba could not run \(securityTool), and the token is still there. "
                 + "Remove it from a terminal:\n\(terminal)"
        }
        if ran.timedOut {
            return "The Keychain did not answer within a minute, and the token is still "
                 + "there. If a window is asking for the login keychain password, answer "
                 + "it or cancel it, then try again. Or remove it from a terminal:\n\(terminal)"
        }
        if ran.status == 0 {
            // Said it was gone and it is not: another item answers to the name.
            return "The Keychain says it removed the token, but one is still there. "
                 + "Remove it from a terminal:\n\(terminal)"
        }
        if blockedByAnotherProgram(ran.output) {
            return "The Keychain did not let the security tool remove the token, because "
                 + "a different program put it there. Remove it from a terminal:\n\(terminal)"
        }
        let said = reason(in: ran.output) ?? "the security tool stopped with status \(ran.status)"
        return "The Keychain refused: \(said), and the token is still there. "
             + "Remove it from a terminal:\n\(terminal)"
    }
}
