# frozen_string_literal: true

require_relative 'gaps'

module NativeCoverage
  # A text report also suitable for the GitHub job summary.
  class Summary
    def initialize(manifest, directory)
      @manifest = manifest
      @directory = directory
    end

    def text
      lines = [heading, "Checkout: #{@manifest['checkout_sha']}",
               "Stages: #{@manifest.fetch('stages').inspect}", @manifest['error'],
               *metrics, *gaps, *Gaps.new(@directory).lines]
      "#{lines.compact.join("\n")}\n"
    end

    private

    def heading
      "Native coverage: #{@manifest['complete'] ? 'complete' : 'partial/unavailable'}; " \
        "policy #{@manifest.dig('policy', 'passed') ? 'passed' : 'failed/unavailable'}"
    end

    def metrics
      @manifest.fetch('policy', {}).fetch('metrics', {}).map do |name, item|
        percentage = 100.0 * item.fetch('covered') / item.fetch('total')
        format('%<name>s: %<covered>d/%<total>d (%<percentage>.4f%%), minimum %<floor>.1f%%: %<status>s',
               name: name, covered: item['covered'], total: item['total'], percentage: percentage,
               floor: item.fetch('minimum_tenths') / 10.0, status: item['passed'] ? 'PASS' : 'FAIL')
      end
    end

    def gaps
      path = File.join(@directory, 'summary.json')
      return [] unless File.file?(path)

      JSON.parse(File.read(path)).fetch('files', []).map do |file|
        "#{file['filename']}: lines #{file['line_covered']}/#{file['line_total']}; " \
          "branches #{file['branch_covered']}/#{file['branch_total']}"
      end
    rescue JSON::ParserError, TypeError, NoMethodError
      ['Per-file counts unavailable: invalid summary.json']
    end
  end
end
