# frozen_string_literal: true

namespace :c do
  desc 'Measure and enforce native coverage (GCC Ruby and gcovr 7.2 required)'
  task :coverage do
    require_relative 'support/native_coverage/measure'
    measurement = NativeCoverage::Measure.new(File.expand_path('..', __dir__))
    measurement.run
    abort 'Native coverage failed; see coverage/c/status.txt and manifest.json' unless measurement.success?
  end

  namespace :coverage do
    desc 'Fetch CI coverage for HEAD (requires authenticated gh; optional RUN, ATTEMPT, PR, REPO, OPEN)'
    task :report do
      require_relative 'support/native_coverage/report'
      exit NativeCoverage::Report.new(File.expand_path('..', __dir__)).run
    end
  end
end
