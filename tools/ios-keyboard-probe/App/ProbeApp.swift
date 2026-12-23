import SwiftUI

@main
struct ProbeApp: App {
    @State private var text = ""
    @FocusState private var focused: Bool

    var body: some Scene {
        WindowGroup {
            VStack(alignment: .leading) {
                Text("Settings > General > Keyboard > Keyboards > Add New Keyboard > Mitsume Probe. Then pick it here with the globe key and tap FP16.")
                    .font(.footnote)
                TextEditor(text: $text).focused($focused).border(.secondary).accessibilityLabel("Input")
            }
            .padding()
            .onAppear { focused = true }
        }
    }
}
