#if canImport(Testing)
import Testing
import CandleFlashAttnV3

@Suite("CandleFlashAttnV3 Swift Export Tests")
struct CandleFlashAttnV3ExportTests {
    @Test("CandleFlashAttnV3 swift module imported cleanly")
    func testSwiftModuleLoads() throws {
        #expect(Bool(true), "CandleFlashAttnV3 swift module imported cleanly")
    }
}
#elseif canImport(XCTest)
import XCTest
import CandleFlashAttnV3

final class CandleFlashAttnV3ExportTests: XCTestCase {
    func testSwiftModuleLoads() throws {
        XCTAssertTrue(true, "CandleFlashAttnV3 swift module imported cleanly")
    }
}
#endif
