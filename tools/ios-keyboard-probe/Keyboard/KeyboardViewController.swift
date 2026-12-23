import UIKit

final class KeyboardViewController: UIInputViewController {
    private let bench = Bench()
    private let queue = DispatchQueue(label: "bench")
    private let output = UITextView()
    private var running = false

    override func viewDidLoad() {
        super.viewDidLoad()
        output.isEditable = false
        output.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        output.text = "start: \(Memory.line)\nlast run reached: \(bench.previous)\n"
        let buttons = UIStackView(arrangedSubviews: [
            button("FP16") { [weak self] in self?.run(quant: 3) },
            button("Q8") { [weak self] in self?.run(quant: 2) },
            button("Insert") { [weak self] in self.map { $0.textDocumentProxy.insertText($0.output.text) } },
            button("Next") { [weak self] in self?.advanceToNextInputMode() },
        ])
        buttons.distribution = .fillEqually
        let stack = UIStackView(arrangedSubviews: [output, buttons])
        stack.axis = .vertical
        stack.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            stack.topAnchor.constraint(equalTo: view.topAnchor),
            stack.bottomAnchor.constraint(equalTo: view.bottomAnchor),
            output.heightAnchor.constraint(equalToConstant: 200),
            buttons.heightAnchor.constraint(equalToConstant: 48),
        ])
        bench.stage("shown")
    }

    private func button(_ title: String, action: @escaping () -> Void) -> UIButton {
        UIButton(configuration: .gray(), primaryAction: UIAction(title: title) { _ in action() })
    }

    private func run(quant: Int32) {
        guard !running else { return }
        running = true
        output.text += quant == 3 ? "== FP16\n" : "== Q8\n"
        queue.async { [weak self, bench] in
            bench.run(quant: quant) { line in DispatchQueue.main.async { self?.output.text += line + "\n" } }
            DispatchQueue.main.async { self?.running = false }
        }
    }
}
