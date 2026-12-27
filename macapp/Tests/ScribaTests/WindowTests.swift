import Foundation
import Testing

@testable import Scriba

/// The words and the rules of the window that can be checked without one.
struct WindowTests {
    @Test("the button that puts a recording next answers, and promises a stop only when there is one")
    func afterTheCurrentOne() {
        let before = PendingPanel.busyText(nextPlace: nil, continues: false)
        #expect(before.contains("Press the button") && before.contains("Then it stops"))
        let asked = PendingPanel.busyText(nextPlace: 0, continues: false)
        #expect(asked.contains("starts as soon as") && !asked.contains("Press the button"))
        #expect(PendingPanel.busyText(nextPlace: 2, continues: false).contains("2 others"))
        for place in [nil, 0, 1] as [Int?] {
            #expect(!PendingPanel.busyText(nextPlace: place, continues: true).contains("stops"))
        }
    }

    @Test("what was left out of a drop is named, and a drop that all went in says nothing")
    func leftOut() {
        #expect(leftOutText(unreadable: [], queued: []) == nil)
        #expect(leftOutText(unreadable: ["notes.txt"], queued: [])?.contains("notes.txt") == true)
        #expect(leftOutText(unreadable: [], queued: ["a.m4a", "b.m4a"])
                == "Already in the queue: a.m4a, b.m4a.")
        #expect(leftOutText(unreadable: [], queued: ["1", "2", "3", "4", "5"])
                == "Already in the queue: 1, 2, 3 and 2 more.")
    }

    static func job(_ name: String, state: String = "done", people: [String] = [],
                    archived: Bool = false) -> JobSummary {
        var names: [String: String] = [:]
        for (i, person) in people.enumerated() { names["SPEAKER_0\(i)"] = person }
        return JobSummary(jobDir: "/jobs/" + name, source: name, sourcePath: "/memos/" + name,
                          recorded: "2026-12-24", duration: 60, state: state, names: names,
                          speakers: 2, sizeMb: 1, hasOutput: state == "done", archived: archived)
    }

    @Test("the list says when a date is only the file's, and still reads a list that does not know")
    func dateOfTheFile() throws {
        func row(_ more: String) throws -> JobSummary {
            let text = #"{"job_dir":"/jobs/a","source":"a.m4a","source_path":"/r/a.m4a","#
                + #""recorded":"2026-12-24","duration":60,"state":"done","names":{},"speakers":2,"#
                + #""size_mb":1,"has_output":true,"archived":false,"failed":"","collection":"x""#
                + more + "}"
            return try JSONDecoder().decode(JobSummary.self, from: Data(text.utf8))
        }
        #expect(try row(#","recorded_source":"file created""#).day == "2026-12-24 (date of the file)")
        #expect(try row(#","recorded_source":"recorded""#).day == "2026-12-24")
        let old = try row("")
        #expect(old.day == "2026-12-24")
        #expect(old.path == canonicalPath("/r/a.m4a") && old.spelled() != old)
        #expect(old.spelled().path == old.path)
    }

    @Test("a search finds accents, people and what is in the queue")
    func search() {
        let jobs = [Self.job("one.m4a", people: ["José"]), Self.job("two.m4a", people: ["Ada"]),
                    Self.job("Nicolò.m4a", state: "transcribed"),
                    Self.job("old.m4a", people: ["Jose Luis"], archived: true)]
        var queue = Queue()
        queue.add([(url: URL(fileURLWithPath: "/memos/josefina.m4a"), collection: ""),
                   (url: URL(fileURLWithPath: "/memos/other.m4a"), collection: "")])

        let all = SidebarRows(jobs: jobs, queue: queue, filter: "")
        #expect(all.queued.count == 2 && all.ready.count == 2)
        #expect(all.unfinished.count == 1 && all.archived.count == 1)

        let jose = SidebarRows(jobs: jobs, queue: queue, filter: " jose ")
        #expect(jose.ready.map { $0.source } == ["one.m4a"])
        #expect(jose.archived.map { $0.source } == ["old.m4a"])
        #expect(jose.queued.map { $0.url.lastPathComponent } == ["josefina.m4a"])
        #expect(SidebarRows(jobs: jobs, queue: queue, filter: "nicolo").unfinished.count == 1)
    }

    @Test("an empty list says nothing matches only when nothing does")
    func emptySentence() {
        func text(_ filter: String, archived: Int = 0, elsewhere: Int = 0) -> String? {
            readySectionEmptyText(loading: false, problem: nil, filter: filter,
                                  archived: archived, elsewhere: elsewhere)
        }
        #expect(text("ada") == "Nothing matches ada.")
        #expect(text("ada", archived: 1) == nil)
        #expect(text("ada", elsewhere: 1) == nil)
        #expect(text("", archived: 38)?.contains("in the archive") == true)
        #expect(text("")?.hasPrefix("Nothing yet") == true)
        // The only recording is in the queue, being done again.
        #expect(text("", elsewhere: 1) == nil)
    }

    @Test("live text is cut at sentences, loses nothing, and what is above never changes")
    func liveTextInParagraphs() {
        #expect(liveParagraphs("").isEmpty)
        #expect(liveParagraphs("Hello there.") == ["Hello there."])

        let sentences = (0..<200).map { "This is sentence number \($0) of the talk." }
        var text = ""
        var last: [String] = []
        for sentence in sentences {
            text += (text.isEmpty ? "" : " ") + sentence
            let now = liveParagraphs(text, length: 100)
            // Everything but the paragraph that was open is as it was.
            #expect(Array(now.prefix(max(last.count - 1, 0))) == Array(last.dropLast()))
            last = now
        }
        #expect(last.joined(separator: " ") == text)
        #expect(last.count > 20)
        #expect(last.dropLast().allSatisfy { $0.hasSuffix(".") && $0.count <= 160 })
        // A language without spaces is still cut somewhere.
        let solid = String(repeating: "\u{8A71}", count: 1000)
        #expect(liveParagraphs(solid, length: 100).joined() == solid)
        #expect(liveParagraphs(solid, length: 100).count > 3)
    }
}
