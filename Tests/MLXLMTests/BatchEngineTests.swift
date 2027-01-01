// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon

private struct BatchTestTokenizer: Tokenizer {
    var bosToken: String? { nil }
    var eosToken: String? { "<eos>" }
    var unknownToken: String? { nil }

    func encode(text: String, addSpecialTokens _: Bool) -> [Int] {
        text.utf8.map(Int.init)
    }

    func decode(tokenIds: [Int], skipSpecialTokens _: Bool) -> String {
        tokenIds.map(String.init).joined(separator: ",")
    }

    func convertTokenToId(_ token: String) -> Int? {
        token == "<eos>" ? 15 : nil
    }

    func convertIdToToken(_ id: Int) -> String? {
        id == 15 ? "<eos>" : "t\(id)"
    }

    func applyChatTemplate(
        messages _: [[String: any Sendable]],
        tools _: [[String: any Sendable]]?,
        additionalContext _: [String: any Sendable]?
    ) throws -> [Int] {
        [1, 2, 3]
    }
}

private struct BatchTestProcessor: UserInputProcessor {
    func prepare(input: UserInput) throws -> LMInput {
        LMInput(tokens: MLXArray([Int32(1), 2, 3]))
    }
}

private final class PrefillRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var value: PrefillParameters?

    func record(_ prefill: PrefillParameters) {
        lock.withLock { value = prefill }
    }

    func get() -> PrefillParameters? {
        lock.withLock { value }
    }
}

private final class SpyBatchModel: Module, LanguageModel, KVCacheDimensionProvider {
    var kvHeads: [Int] { [1] }
    private let vocabSize = 20
    private let scriptedTokens: [Int32]
    private var stepIndex = 0
    private let recorder: PrefillRecorder?
    private let useState: Bool

    init(scriptedTokens: [Int32], useState: Bool = true, recorder: PrefillRecorder? = nil) {
        self.scriptedTokens = scriptedTokens
        self.useState = useState
        self.recorder = recorder
        super.init()
    }

    func prepare(
        _ input: LMInput,
        cache _: [KVCache],
        state _: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        recorder?.record(prefill)
        return .tokens(input.text)
    }

    func callAsFunction(
        _ inputs: LMInput.Text,
        cache: [KVCache]?,
        state _: LMOutput.State?
    ) -> LMOutput {
        let length = inputs.tokens.dim(1)
        if let cache {
            for layer in cache {
                let zeros = MLXArray.zeros([1, 1, length, 1], dtype: .float32)
                _ = layer.update(keys: zeros, values: zeros)
            }
        }
        let target = scriptedTokens[min(stepIndex, scriptedTokens.count - 1)]
        stepIndex += 1
        var row = Array(repeating: Float(-10), count: vocabSize)
        row[Int(target)] = 10
        let logits = MLXArray(row, [1, 1, vocabSize])
        let outState: LMOutput.State? = useState ? LMOutput.State() : nil
        return LMOutput(logits: logits, state: outState)
    }
}

final class BatchEngineTests: XCTestCase {
    func testPrefillForwardsSlotParametersAndDecodesExpectedTokens() async {
        let recorder = PrefillRecorder()
        let engine = BatchEngine(
            context: ModelContext(
                configuration: ModelConfiguration(id: "batch-test"),
                model: SpyBatchModel(
                    scriptedTokens: [4, 5, 6, 7], useState: true, recorder: recorder),
                processor: BatchTestProcessor(),
                tokenizer: BatchTestTokenizer()),
            maxBatchSize: 1)

        var params = GenerateParameters(maxTokens: 4, temperature: 0)
        params.prefill = PrefillParameters(stepSize: 128, chunking: .remainder)
        params.enableCompiledBatchDecode = false

        let (_, stream) = await engine.submit(
            input: LMInput(tokens: MLXArray([Int32(1), 2, 3, 4])),
            parameters: params)

        var tokens: [Int] = []
        var stopReason: GenerateStopReason?
        for await event in stream {
            switch event {
            case .token(let id):
                tokens.append(id)
            case .info(let info):
                stopReason = info.stopReason
            }
        }

        XCTAssertEqual(recorder.get()?.stepSize, 128)
        XCTAssertEqual(recorder.get()?.chunking, .remainder)
        XCTAssertEqual(tokens, [4, 5, 6, 7])
        XCTAssertEqual(stopReason, .length)
    }

    func testDecodeStopsAtEOSWithSingleSlotFusedEval() async {
        let engine = BatchEngine(
            context: ModelContext(
                configuration: ModelConfiguration(id: "batch-eos-test"),
                model: SpyBatchModel(scriptedTokens: [8, 9, 15, 11], useState: false),
                processor: BatchTestProcessor(),
                tokenizer: BatchTestTokenizer()),
            maxBatchSize: 1)

        var params = GenerateParameters(maxTokens: 10, temperature: 0)
        params.enableCompiledBatchDecode = false

        let (_, stream) = await engine.submit(
            input: LMInput(tokens: MLXArray([Int32(1), 2, 3])),
            parameters: params)

        var tokens: [Int] = []
        var stopReason: GenerateStopReason?
        for await event in stream {
            switch event {
            case .token(let id):
                tokens.append(id)
            case .info(let info):
                stopReason = info.stopReason
            }
        }

        XCTAssertEqual(tokens, [8, 9])
        XCTAssertEqual(stopReason, .stop)
    }
}
