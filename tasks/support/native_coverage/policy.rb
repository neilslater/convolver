# frozen_string_literal: true

require 'json'

module NativeCoverage
  # Uses integer counts: gcovr 7.2's fail-under flags round before comparing.
  class Policy
    FLOORS = { 'line' => 985, 'branch' => 965, 'function' => 1000 }.freeze
    FILES = %w[convolver.c fft_shape.c raw_helpers.h raw_loop.h].map { |name| "ext/convolver/#{name}" }.freeze

    def initialize(summary)
      @summary = summary
      validate!
    end

    def result
      metrics = FLOORS.to_h { |name, floor| [name, metric(name, floor)] }
      { 'version' => 1, 'passed' => metrics.values.all? { |item| item.fetch('passed') }, 'metrics' => metrics }
    end

    private

    def metric(name, floor)
      covered, total = counts(@summary, name)
      { 'covered' => covered, 'total' => total, 'minimum_tenths' => floor,
        'passed' => covered * 1000 >= total * floor }
    end

    def counts(data, name)
      values = data.values_at("#{name}_covered", "#{name}_total")
      unless values.all? { |value| value.is_a?(Integer) && value >= 0 } && values.first <= values.last
        raise Error, "Invalid #{name} coverage counts"
      end

      values
    end

    def validate!
      raise Error, 'Unsupported gcovr summary schema' unless @summary['gcovr/summary_format_version'] == '0.6'

      files = @summary.fetch('files')
      validate_files!(files)
      FLOORS.each_key { |name| validate_totals!(files, name) }
    rescue KeyError, NoMethodError, TypeError => e
      raise Error, "Invalid coverage summary: #{e.message}"
    end

    def validate_files!(files)
      paths = files.map { |file| file.fetch('filename') }
      raise Error, 'Duplicate coverage files' unless paths.uniq == paths
      raise Error, 'Missing native source coverage' unless (FILES - paths).empty?
      return if paths.all? { |path| path.match?(%r{\Aext/convolver/[\w.-]+\.[ch]\z}) }

      raise Error, 'Unexpected coverage source path'
    end

    def validate_totals!(files, name)
      covered, total = counts(@summary, name)
      sums = files.map { |file| counts(file, name) }.transpose.map(&:sum)
      return if total.positive? && sums == [covered, total]

      raise Error, "Missing or inconsistent #{name} coverage totals"
    end
  end
end
