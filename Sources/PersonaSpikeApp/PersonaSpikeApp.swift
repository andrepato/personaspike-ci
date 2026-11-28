#if canImport(SwiftUI)
import SwiftUI
#if canImport(UIKit)
import UIKit

/// App delegate: background-URL-session events hook for the
/// downloader, plus lifecycle-observer startup.
final class PersonaAppDelegate: NSObject, UIApplicationDelegate {
    func application(_ application: UIApplication,
                     didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil) -> Bool {
        LifecycleObserver.shared.start()
        _ = Downloader.shared  // re-adopt background downloads early
        // Build 5: register the BGContinuedProcessingTask launch
        // handler during launch, unconditionally, before any UI can
        // submit — builds ≤4 registered lazily at the first Generate
        // tap (and under the wrong identifier; see BGContinuedManager).
        // The result is logged as "BG registered: …".
        BGContinuedManager.registerHandler()
        return true
    }

    func application(_ application: UIApplication,
                     handleEventsForBackgroundURLSession identifier: String,
                     completionHandler: @escaping () -> Void) {
        Downloader.shared.setBackgroundCompletionHandler(completionHandler)
    }
}
#endif

@main
struct PersonaSpikeApp: App {
    #if canImport(UIKit)
    @UIApplicationDelegateAdaptor(PersonaAppDelegate.self) private var appDelegate
    #endif

    var body: some Scene {
        WindowGroup {
            ContentView()
        }
    }
}
#else
@main
enum PersonaSpikeApp {
    static func main() {
        print("PersonaSpike needs SwiftUI; build it for iOS with xtool.")
    }
}
#endif
