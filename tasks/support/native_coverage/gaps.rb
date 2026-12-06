# frozen_string_literal: true

module NativeCoverage
  # Shared headers remain visible; no line or branch exclusions are applied.
  class Gaps
    def initialize(directory)
      @path = File.join(directory, 'data.json')
    end

    def lines
      return [] unless File.file?(@path)

      JSON.parse(File.read(@path)).fetch('files').map { |file| describe(file) }
    rescue JSON::ParserError, KeyError, TypeError, NoMethodError
      ['Detailed gap inventory unavailable: invalid data.json']
    end

    private

    def describe(file)
      lines = file.fetch('lines')
      missed = lines.select { |line| line.fetch('count').zero? }
      partial = lines.select { |line| incomplete?(line) }
      "#{file['file']}: missed lines #{numbers(missed)}; incomplete branches at #{numbers(partial)}"
    end

    def incomplete?(line)
      line.fetch('branches', []).any? { |branch| branch.fetch('count').zero? }
    end

    def numbers(lines)
      lines.map { |line| line['line_number'] }.join(', ')
    end
  end
end
