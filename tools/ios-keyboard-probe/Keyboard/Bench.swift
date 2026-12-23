import Foundation

/// Opens the model and types the sentences of nano_live.tsv, reporting after each stage. The last stage reached is kept
/// in the defaults, so that the next launch can tell where the system killed the extension.
final class Bench {
    private static let stageKey = "stage"
    private static let resultsKey = "results"
    private var runtime: OpaquePointer?
    let previous = UserDefaults.standard.string(forKey: Bench.stageKey) ?? "none"

    // The system may show a new keyboard in the same process: without this, each would leave its engine behind.
    deinit {
        if let runtime { mitsume_ggml_close(runtime) }
    }

    /// Everything reported so far, so that it can be read from the Mac (see README.md).
    private func save(_ text: String) {
        let results = UserDefaults.standard.stringArray(forKey: Self.resultsKey) ?? []
        UserDefaults.standard.set(results + ["\(Date.now.formatted(.iso8601)) pid \(getpid()) \(text)"], forKey: Self.resultsKey)
        CFPreferencesAppSynchronize(kCFPreferencesCurrentApplication)
    }

    func stage(_ name: String) {
        UserDefaults.standard.set("\(name) at \(Memory.line)", forKey: Self.stageKey)
        CFPreferencesAppSynchronize(kCFPreferencesCurrentApplication)
        NSLog("PROBE %@: %@", name, Memory.line)
    }

    /// lm_quant 3 is FP16 (what Kotoha uses), 2 is Q8.
    func run(quant: Int32, report: @escaping (String) -> Void) {
        func say(_ text: String) {
            NSLog("PROBE %@", text)
            save(text)
            report(text)
        }
        say(quant == 3 ? "== FP16" : "== Q8")
        guard let model = Bundle.main.url(forResource: "model", withExtension: nil),
              let table = Bundle.main.url(forResource: "nano_live", withExtension: "tsv"),
              let rows = try? String(contentsOf: table, encoding: .utf8) else { return say("no model in the bundle") }
        if let runtime { mitsume_ggml_close(runtime) }
        stage("opening")
        let start = ContinuousClock.now
        runtime = model.path.withCString { path in
            var config = MitsumeGgmlConfig(model_dir: path, device_mode: 1, lm_quant: quant, n_threads: 0)
            return mitsume_ggml_open(&config)
        }
        guard let runtime else { return say("open failed") }
        stage("opened")
        say("open \(ms(start.duration(to: .now))) ms: \(Memory.line)")

        var sme2: Int32 = 0
        var size = MemoryLayout<Int32>.size
        sysctlbyname("hw.optional.arm.FEAT_SME2", &sme2, &size, nil, 0)
        let expected = sme2 != 0 ? 2 : 3
        var times: [Double] = []
        var differ = 0
        let lines = rows.split(separator: "\n").dropFirst()
        for (index, line) in lines.enumerated() {
            let fields = line.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
            mitsume_ggml_reset_live(runtime)
            var text = ""
            var reading = ""
            for character in fields[1] {
                reading.append(character)
                var list = MitsumeGgmlCandidateList(items: nil, count: 0)
                let start = ContinuousClock.now
                let status = mitsume_ggml_convert_live(runtime, fields[0], reading, 1, &list)
                times.append(ms(start.duration(to: .now)))
                if status == 0, list.count > 0 { text = String(cString: list.items[0].text) }
                mitsume_ggml_candidate_list_free(&list)
            }
            if text != fields[expected] { differ += 1 }
            if index % 25 == 24 {
                stage("sentence \(index + 1)")
                say("\(index + 1) sentences: \(Memory.line)")
            }
        }
        times.sort()
        let at = { (q: Double) in times[Int(Double(times.count - 1) * q)] }
        say(String(format: "sme2 %d, p50 %.2f, p95 %.2f, max %.2f ms, %d/%d differ", sme2, at(0.5), at(0.95), at(1),
                   differ, lines.count))
        stage("finished")
    }

    private func ms(_ duration: Duration) -> Double {
        (Double(duration.components.seconds) * 1e3 + Double(duration.components.attoseconds) / 1e15).rounded(toPlaces: 2)
    }
}

private extension Double {
    func rounded(toPlaces places: Int) -> Double {
        let scale = pow(10, Double(places))
        return (self * scale).rounded() / scale
    }
}
