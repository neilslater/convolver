# frozen_string_literal: true

module NativeCoverage
  # Concise provenance and the original diagnostic summary; full metadata stays on disk.
  class Display
    def initialize(output, selection)
      @output = output
      @selection = selection
    end

    def report(verification, directory)
      @output.puts("Tested checkout: #{verification.checkout || 'unverified'}; attempt #{@selection.attempt}")
      @output.puts('WARNING: report does not verify current HEAD') unless verification.matching
      overall = @selection.run['conclusion'] || @selection.run['status']
      @output.puts("Native job: #{@selection.job['conclusion']}; overall CI: #{overall}")
      manifest = verification.manifest
      identity(manifest)
      summary(directory)
    end

    private

    def identity(manifest)
      @output.puts('Legacy report: coverage floors were not enforced by this workflow') if manifest['legacy']
      pr = manifest.dig('github', 'pull_request')
      @output.puts("PR merge measurement: ##{pr['number']}; head #{pr['head_sha']}; base #{pr['base_sha']}") if pr
      toolchain(manifest.fetch('toolchain', {}))
      @output.puts("Run created: #{@selection.run['created_at']}; job completed: #{@selection.job['completed_at']}")
    end

    def toolchain(tools)
      return if tools.empty?

      @output.puts("Toolchain: #{tools['ruby']}; #{tools['gcovr'].to_s.lines.first.to_s.strip}")
    end

    def summary(directory)
      path = %w[status.txt summary.txt].map { |name| File.join(directory, name) }.find { |file| File.file?(file) }
      @output.puts(File.read(path)) if path
    end
  end
end
