import Darwin

/// What the system counts against this process, and what is left before it kills the process (0 where there is no limit).
enum Memory {
    static var footprint: (now: Double, peak: Double) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return (0, 0) }
        return (Double(info.phys_footprint) / 1e6, Double(info.ledger_phys_footprint_peak) / 1e6)
    }

    static var available: Double { Double(os_proc_available_memory()) / 1e6 }

    static var line: String {
        let (now, peak) = footprint
        return String(format: "%.1f MB, peak %.1f, left %.1f", now, peak, available)
    }
}
